import torch
import torch.nn as nn
import torch.nn.functional as F
from model.diffusion.modules import SinusoidalPosEmb


def _get_activation_fn(activation):
    if activation == "relu": return F.relu
    if activation == "gelu": return nn.GELU(approximate="tanh")
    if activation == "glu": return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")


def _with_pos_embed(tensor, pos=None):
    return tensor if pos is None else tensor + pos


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * -(torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        pe = self.pe[: x.size(0)]
        pe = pe.repeat((1, x.size(1), 1))
        return pe


class _TimeNetwork(nn.Module):
    def __init__(self, time_dim, out_dim, learnable_w=False):
        assert time_dim % 2 == 0, "time_dim must be even!"
        half_dim = time_dim // 2
        super().__init__()
        w = torch.exp(torch.arange(half_dim, dtype=torch.float) * -(torch.log(torch.tensor(10000.0)) / (half_dim - 1)))
        self.register_parameter("w", nn.Parameter(w, requires_grad=learnable_w))
        self.out_net = nn.Sequential(nn.Linear(time_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, x):
        x = x[:, None] * self.w[None]
        x = torch.cat((torch.cos(x), torch.sin(x)), dim=1)
        return self.out_net(x)


class _ShiftScaleMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim)
        self.shift = nn.Linear(dim, dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.xavier_uniform_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, x, cond):
        c = self.act(cond)
        return x * self.scale(c)[None] + self.shift(c)[None]


class _ZeroScaleMod(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def forward(self, x, cond):
        c = self.act(cond)
        return x * self.scale(c)[None]


class _SelfAttnEncoder(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = F.gelu

    def forward(self, src, pos):
        q = k = _with_pos_embed(src, pos)
        src2, _ = self.self_attn(q, k, value=src, need_weights=False)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout3(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src


class _DiTDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = F.gelu
        self.attn_mod1 = _ShiftScaleMod(d_model)
        self.attn_mod2 = _ZeroScaleMod(d_model)
        self.mlp_mod1 = _ShiftScaleMod(d_model)
        self.mlp_mod2 = _ZeroScaleMod(d_model)

    def forward(self, x, t, cond):
        c = cond + t
        x2 = self.attn_mod1(self.norm1(x), c)
        x2, _ = self.self_attn(x2, x2, x2, need_weights=False)
        x = self.attn_mod2(self.dropout1(x2), c) + x
        x2 = self.mlp_mod1(self.norm2(x), c)
        x2 = self.linear2(self.dropout3(self.activation(self.linear1(x2))))
        x = self.mlp_mod2(x2, c) + x
        return x


class _FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_size):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_size)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))

    def forward(self, x, t, cond):
        c = cond + t
        shift, scale = self.ada(c).chunk(2, dim=1)
        x = x * scale.unsqueeze(1) + shift.unsqueeze(1)
        return self.linear(self.norm(x))


class DiTBlockAdaLN(nn.Module):
    def __init__(
        self,
        action_dim,
        cond_dim,
        obs_dim,
        time_dim=128,
        horizon_steps=8,
        embed_dim=256,
        depth=3,
        nhead=4,
        dim_feedforward=512,
        dropout=0.1,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.time_net = _TimeNetwork(time_dim, embed_dim)
        self.act_proj = nn.Linear(action_dim, embed_dim)
        self.cond_proj = nn.Linear(cond_dim, embed_dim)
        self.pos_enc = _PositionalEncoding(embed_dim)
        self.dec_pos = nn.Parameter(torch.zeros(horizon_steps, 1, embed_dim))
        self.encoders = nn.ModuleList([
            _SelfAttnEncoder(embed_dim, nhead, dim_feedforward, dropout)
            for _ in range(depth)
        ])
        self.decoders = nn.ModuleList([
            _DiTDecoderLayer(embed_dim, nhead, dim_feedforward, dropout)
            for _ in range(depth)
        ])
        self.final = _FinalLayer(embed_dim, action_dim)

    def forward(self, x, time, cond):
        B, T, _ = x.shape
        t_emb = self.time_net(time)  # (B, E)
        x_tok = self.act_proj(x)
        c_tok = self.cond_proj(cond['state'])
        src = (x_tok + c_tok).transpose(0,1)  # (T, B, E)
        pos = self.pos_enc(src)
        for enc in self.encoders:
            src = enc(src, pos)
        h = src + self.dec_pos  # (T, B, E)
        cond_vec = src.mean(dim=0)  # (B, E)
        for dec in self.decoders:
            h = dec(h, t_emb, cond_vec)
        h = h.transpose(0,1)  # (B, T, E)
        return self.final(h, t_emb, cond_vec)
