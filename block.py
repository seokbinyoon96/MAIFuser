"""MAIFuser blocks: multivariate attention (MMA) -> agent attention (AA) -> FFN, each with AdaLN-Zero.

MMA attends among the 2F+1 tokens of each aircraft (aircraft folded into the batch, which equals
block-diagonal attention over all N(2F+1) tokens). AA attends among the N agent tokens and writes
the result back to slot 0; the following MMA spreads it to that aircraft's variate tokens.
"""

import torch
from torch import Tensor, nn


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift


def _per_aircraft(p: Tensor) -> Tensor:
    """Condition-derived parameters [B,D] or [B,N,D] -> [B,N or 1,D]."""
    return p[:, None, :] if p.ndim == 2 else p


class MAIFuserBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.01):
        super().__init__()
        self.multivariate_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.agent_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_mma = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm_aa = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.norm_ffn = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)
        # (gate, shift, scale) for MMA, AA and FFN, zero-initialized so every block starts as the identity
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens: Tensor, condition: Tensor) -> Tensor:
        """tokens [B,N,K,D]; condition [B,D] or [B,N,D]."""
        b, n, k, d = tokens.shape
        gm, bm, sm, ga, ba, sa, gf, bf, sf = map(_per_aircraft, self.modulation(condition).chunk(9, -1))

        h = modulate(self.norm_mma(tokens), bm[:, :, None], sm[:, :, None]).reshape(b * n, k, d)
        h = self.multivariate_attention(h, h, h, need_weights=False)[0]
        tokens = tokens + gm[:, :, None] * self.dropout(h.reshape(b, n, k, d))

        agents = tokens[:, :, 0]
        h = modulate(self.norm_aa(agents), ba, sa)
        h = self.agent_attention(h, h, h, need_weights=False)[0]
        agents = agents + ga * self.dropout(h)
        tokens = torch.cat((agents.unsqueeze(2), tokens[:, :, 1:]), dim=2)

        h = modulate(self.norm_ffn(tokens), bf[:, :, None], sf[:, :, None])
        return tokens + gf[:, :, None] * self.dropout(self.ffn(h))


class FinalMMABlock(nn.Module):
    """One last MMA pass (no AA, no FFN) so the future tokens read the final agent tokens."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.01):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 3 * d_model))
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens: Tensor, condition: Tensor) -> Tensor:
        b, n, k, d = tokens.shape
        gate, shift, scale = map(_per_aircraft, self.modulation(condition).chunk(3, -1))
        h = modulate(self.norm(tokens), shift[:, :, None], scale[:, :, None]).reshape(b * n, k, d)
        h = self.attention(h, h, h, need_weights=False)[0]
        return tokens + gate[:, :, None] * self.dropout(h.reshape(b, n, k, d))
