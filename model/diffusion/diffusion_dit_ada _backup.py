import torch
import torch.nn as nn
from model.diffusion.modules import SinusoidalPosEmb
import torch.backends.cuda

class AdaLNModulation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.SiLU()
        self.shift = nn.Linear(dim, dim)
        self.scale = nn.Linear(dim, dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, x, cond):
        cond = self.act(cond)
        return x * self.scale(cond).unsqueeze(1) + self.shift(cond).unsqueeze(1)


class DiTBlockAdaLN(nn.Module):
    def __init__(
        self,
        obs_dim,
        action_dim,
        cond_dim,
        time_dim,
        horizon_steps,
        embed_dim=512,
        depth=8,
        n_heads=8,
    ):
        super().__init__()
        # ✅ 在构造函数最前添加这三行

        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cond_dim = cond_dim
        self.horizon_steps = horizon_steps
        self.time_dim = time_dim
        self.modulation_proj = nn.Linear(time_dim, embed_dim)

        self.time_embedding = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        self.action_proj = nn.Linear(action_dim, embed_dim)
        self.cond_proj = nn.Linear(cond_dim, embed_dim)
        self.time_proj = nn.Linear(time_dim, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=2048,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.norm = nn.LayerNorm(embed_dim)
        self.adaLN = AdaLNModulation(embed_dim)
        self.out_proj = nn.Linear(embed_dim, action_dim)

    def forward(self, x, time, cond, **kwargs):
        B, T, _ = x.shape
        state = cond["state"]  # (B, T, cond_dim)

        t_emb = self.time_embedding(time).view(B, self.time_dim)
        t_proj = self.time_proj(t_emb).unsqueeze(1).repeat(1, T, 1)

        x_proj = self.action_proj(x)
        cond_proj = self.cond_proj(state)
        h = x_proj + cond_proj + t_proj

        h = self.transformer(h)
        h = self.norm(h)
        mod_cond = self.modulation_proj(t_emb)
        h = self.adaLN(h, mod_cond)

        return self.out_proj(h)
