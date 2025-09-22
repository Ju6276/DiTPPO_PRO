import torch
import torch.nn as nn
import torch.nn.functional as F
from model.diffusion.modules import SinusoidalPosEmb
import torch.backends.cuda
from copy import deepcopy
from model.diffusion.modules import SinusoidalPosEmb
from model.common.modules import SpatialEmb, RandomShiftsAug
import einops
import numpy as np

import copy


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return nn.GELU(approximate="tanh")
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")


def _with_pos_embed(tensor, pos=None):
    return tensor if pos is None else tensor + pos


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # Compute the positional encodings once in log space
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)

        Returns:
            Tensor of shape (seq_len, batch_size, d_model) with positional encodings added
        """
        pe = self.pe[: x.shape[0]]
        pe = pe.repeat((1, x.shape[1], 1))
        return pe.detach().clone()


class _TimeNetwork(nn.Module):
    def __init__(self, time_dim, out_dim, learnable_w=False):
        assert time_dim % 2 == 0, "time_dim must be even!"
        half_dim = int(time_dim // 2)
        super().__init__()

        w = np.log(10000) / (half_dim - 1)
        w = torch.exp(torch.arange(half_dim) * -w).float()
        self.register_parameter("w", nn.Parameter(w, requires_grad=learnable_w))

        self.out_net = nn.Sequential(
            nn.Linear(time_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )

    def forward(self, x):
        assert len(x.shape) == 1, "assumes 1d input timestep array"
        x = x[:, None] * self.w[None]
        x = torch.cat((torch.cos(x), torch.sin(x)), dim=1)
        return self.out_net(x)


class _SelfAttnEncoder(nn.Module):
    def __init__(
        self, d_model, nhead=8, dim_feedforward=2048, dropout=0.1, activation="gelu"
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def forward(self, src, pos):
        q = k = _with_pos_embed(src, pos)
        src2, _ = self.self_attn(q, k, value=src, need_weights=False)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


class _ShiftScaleMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim)
        self.shift = nn.Linear(dim, dim)

    def forward(self, x, c):
        c = self.act(c)
        return x * self.scale(c)[None] + self.shift(c)[None]

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.scale.weight)
        nn.init.xavier_uniform_(self.shift.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.bias)


class _ZeroScaleMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim)

    def forward(self, x, c):
        c = self.act(c)
        return x * self.scale(c)[None]

    def reset_parameters(self):
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)


class _DiTDecoder(nn.Module):
    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="gelu"
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        # create modulation layers
        self.attn_mod1 = _ShiftScaleMod(d_model)
        self.attn_mod2 = _ZeroScaleMod(d_model)
        self.mlp_mod1 = _ShiftScaleMod(d_model)
        self.mlp_mod2 = _ZeroScaleMod(d_model)

    def forward(self, x, t, cond):
        # process the conditioning vector first
        cond = torch.mean(cond, axis=0)
        cond = cond + t

        x2 = self.attn_mod1(self.norm1(x), cond)
        x2, _ = self.self_attn(x2, x2, x2, need_weights=False)
        x = self.attn_mod2(self.dropout1(x2), cond) + x

        x2 = self.mlp_mod1(self.norm2(x), cond)
        x2 = self.linear2(self.dropout2(self.activation(self.linear1(x2))))
        x2 = self.mlp_mod2(self.dropout3(x2), cond)
        return x + x2

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        for s in (self.attn_mod1, self.attn_mod2, self.mlp_mod1, self.mlp_mod2):
            s.reset_parameters()


class _FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_size, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, t, cond):
        # process the conditioning vector first
        cond = torch.mean(cond, axis=0)
        cond = cond + t

        shift, scale = self.adaLN_modulation(cond).chunk(2, dim=1)
        x = x * scale.unsqueeze(1) + shift.unsqueeze(1)
        x = self.linear(x)
        return x

    def reset_parameters(self):
        for p in self.parameters():
            nn.init.zeros_(p)


class _TransformerEncoder(nn.Module):
    def __init__(self, base_module, num_layers):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(base_module) for _ in range(num_layers)]
        )

        for l in self.layers:
            l.reset_parameters()

    def forward(self, src, pos):
        x, outputs = src, []
        for layer in self.layers:
            x = layer(x, pos)
            outputs.append(x)
        return outputs


class _TransformerDecoder(_TransformerEncoder):
    def forward(self, src, t, all_conds):
        x = src
        for layer, cond in zip(self.layers, all_conds):
            x = layer(x, t, cond)
        return x

class DiTBlockAdaLN(nn.Module):
    def __init__(
        self,
        action_dim: int,
        cond_dim: int,
        obs_dim: int,
        time_dim: int = 128,
        horizon_steps: int = 8,
        embed_dim: int = 256,
        depth: int = 3,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        
    ):
        super().__init__()
        # 关闭不兼容的 CUDA SDP 优化
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

        # Time embedding network
        self.time_net = _TimeNetwork(time_dim, embed_dim)
        # Project action tokens and condition tokens
        self.act_proj = nn.Sequential(
            nn.Linear(action_dim, action_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_dim, embed_dim),
        )
        self.cond_proj = nn.Linear(cond_dim, embed_dim)

        # Positional encodings
        self.pos_enc = _PositionalEncoding(embed_dim)
        self.dec_pos = nn.Parameter(torch.empty(horizon_steps, 1, embed_dim))
        nn.init.xavier_uniform_(self.dec_pos)

        # Encoder stack
        base_enc = _SelfAttnEncoder(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
        )
        self.encoder = _TransformerEncoder(base_enc, depth)

        # Decoder stack
        base_dec = _DiTDecoder(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
        )
        self.decoder = _TransformerDecoder(base_dec, depth)

        # Final output layer
        self.final = _FinalLayer(embed_dim, action_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: dict) -> torch.Tensor:
        """
        x: [B, Ta, Da]
        t: [B]
        cond['state']: [B, To, Do] or [B, cond_dim]
        Returns:
            out: [B, Ta, action_dim]
        """
        B, Ta, Da = x.shape
        # Prepare condition state
        state = cond['state']
        if state.dim() == 3:
            state = state.view(B, -1)
        # Time embedding
        t_emb = self.time_net(t)  # [B, E]
        # Project tokens
        c_tok = self.cond_proj(state)  # [B, E]
        x_tok = self.act_proj(x)       # [B, Ta, E]

        # Add condition and transpose for transformer
        src = (x_tok + c_tok.unsqueeze(1)).transpose(0, 1)  # [Ta, B, E]
        # Positional encoding
        pos = self.pos_enc(src)      # [Ta, B, E]

        # Encoder
        enc_outs = self.encoder(src, pos)  # List of [Ta, B, E]

        # Decoder initialization
        h = src + self.dec_pos            # [Ta, B, E]
        # Use top encoder layer for final conditioning
        cond_vec = enc_outs[-1].mean(0)   # [B, E]

        # Decoder per layer
        for i, dec_layer in enumerate(self.decoder.layers):
            h = dec_layer(h, t_emb, enc_outs[i])

        # Final output
        h = h.transpose(0, 1)            # [B, Ta, E]
        out = self.final(h, t_emb, cond_vec)  # [B, Ta, action_dim]
        return out

    


class VisionDiTBlockAdaLN(nn.Module):
    """
    完全复刻 VisionDiffusionMLP 的多帧 ViT 视觉处理逻辑，
    并将视觉特征与状态合并后送入 DiTBlockAdaLN。
    """
    def __init__(
        self,
        backbone: nn.Module,
        action_dim: int,
        cond_dim: int,
        obs_dim: int,
        img_cond_steps: int = 1,
        num_img: int = 1,
        time_dim: int = 128,
        horizon_steps: int = 8,
        embed_dim: int = 256,
        depth: int = 3,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        augment: bool = False,
        spatial_emb: int = 0,
        visual_feature_dim: int = 128,   # 与 VisionDiffusionMLP 中同名参数
    ):
        super().__init__()
        # 关闭不兼容的 CUDA SDP 优化
        # torch.backends.cuda.enable_flash_sdp(False)
        # torch.backends.cuda.enable_mem_efficient_sdp(False)
        # torch.backends.cuda.enable_math_sdp(True)
        # vision
        self.backbone = backbone
        if augment:
            self.aug = RandomShiftsAug(pad=4)
        self.augment = augment
        self.num_img = num_img
        self.img_cond_steps = img_cond_steps
        if spatial_emb > 0:
            assert spatial_emb > 1, "this is the dimension"
            if num_img > 1:
                self.compress1 = SpatialEmb(
                    num_patch=self.backbone.num_patch,
                    patch_dim=self.backbone.patch_repr_dim,
                    prop_dim=cond_dim,
                    proj_dim=spatial_emb,
                    dropout=dropout,
                )
                self.compress2 = deepcopy(self.compress1)
            else:
                self.compress = SpatialEmb(
                    num_patch=self.backbone.num_patch,
                    patch_dim=self.backbone.patch_repr_dim,
                    prop_dim=cond_dim,
                    proj_dim=spatial_emb,
                    dropout=dropout,
                )
            # 计算视觉特征维度
            vis_feat_dim = spatial_emb * num_img
        else:
            self.compress = nn.Sequential(
                nn.Linear(self.backbone.repr_dim, visual_feature_dim),
                nn.LayerNorm(visual_feature_dim),
                nn.Dropout(dropout),
                nn.ReLU(),
            )
            # 计算视觉特征维度
            vis_feat_dim = visual_feature_dim
        # --- DiTBlockAdaLN 部分参数 ---
        self.time_net = _TimeNetwork(time_dim, embed_dim)
        self.act_proj = nn.Sequential(
            nn.Linear(action_dim, action_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_dim, embed_dim),
        )
        # condition 总维度 = 视觉特征 + 状态展平
        cond_dim_total = vis_feat_dim + cond_dim
        self.cond_proj = nn.Linear(cond_dim_total, embed_dim)

        self.pos_enc = _PositionalEncoding(embed_dim)
        self.dec_pos = nn.Parameter(torch.empty(horizon_steps, 1, embed_dim))
        nn.init.xavier_uniform_(self.dec_pos)

        # Encoder stack
        enc_block = _SelfAttnEncoder(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
        )
        self.encoder = _TransformerEncoder(enc_block, num_layers=depth)

        # Decoder stack
        dec_block = _DiTDecoder(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
        )
        self.decoder = _TransformerDecoder(dec_block, num_layers=depth)

        # Final layer
        self.final = _FinalLayer(embed_dim, action_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: dict) -> torch.Tensor:
        """
        Args:
            x:     [B, Ta, Da]  动作 tokens
            cond:  {'state': [B, To, Do] or [B, cond_dim],
                   'rgb': [B, T_rgb, C, H, W]}
            t:     [B]  时间步
        Returns:
            out: [B, Ta, action_dim]
        """
        B, Ta, Da = x.shape
        _, T_rgb, C, H, W = cond['rgb'].shape

        # --- 1) Flatten 状态 ---
        state = cond['state']
        if state.dim() == 3:
            state = state.view(B, -1)
        # state now [B, cond_dim]

        # --- 2) 视觉处理 ---
        rgb = cond['rgb'][:, -self.img_cond_steps:]
        # convert rgb to float32 for augmentation
        rgb = rgb.float()
        if self.num_img > 1:
            rgb = rgb.reshape(B, T_rgb, self.num_img, 3, H, W)
            rgb = einops.rearrange(rgb, "b t n c h w -> b n (t c) h w")
            rgb1, rgb2 = rgb[:, 0], rgb[:, 1]
            if self.augment:
                rgb1, rgb2 = self.aug(rgb1), self.aug(rgb2)
            feat1 = self.backbone(rgb1)
            feat2 = self.backbone(rgb2)
            feat1 = self.compress1(feat1, state)
            feat2 = self.compress2(feat2, state)
            vis_feat = torch.cat([feat1, feat2], dim=-1)  # [B, vis_feat_dim]
        else:
            rgb = einops.rearrange(rgb, "b t c h w -> b (t c) h w")
            if self.augment:
                rgb = self.aug(rgb)
            feat = self.backbone(rgb)
            if isinstance(self.compress, SpatialEmb):
                vis_feat = self.compress(feat, state)
            else:
                vis_feat = feat.flatten(1)
                vis_feat = self.compress(vis_feat)  # [B, vis_feat_dim]

        # --- 3) 拼接条件向量 ---
        
        cond_vec = torch.cat([vis_feat, state], dim=-1)  # [B, cond_dim_total]

        # --- 4) DiTBlockAdaLN 流程 ---
        t_emb = self.time_net(t)               # [B, embed_dim]
        x_tok = self.act_proj(x)               # [B, Ta, embed_dim]
        c_tok = self.cond_proj(cond_vec)       # [B, embed_dim]

        src = (x_tok + c_tok.unsqueeze(1)).transpose(0, 1)  # [Ta, B, E]
        pos = self.pos_enc(src)                            # [Ta, B, E]
        enc_outs = self.encoder(src, pos)                  # list of [Ta, B, E]

        h = src + self.dec_pos                              # [Ta, B, E]
        for i, dec in enumerate(self.decoder.layers):
            h = dec(h, t_emb, enc_outs[i])

        h = h.transpose(0, 1)                               # [B, Ta, embed_dim]
        out = self.final(h, t_emb, enc_outs[-1].mean(0))    # [B, Ta, action_dim]
        return out
