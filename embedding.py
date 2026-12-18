"""Scene tokens and conditioning embeddings.

Each aircraft becomes 2F+1 tokens: [agent; F observed variates; F noisy-future variates].
Every token gets a learnable variate embedding (F+1 ids, shared by observed and future
variates of the same feature) and a type embedding (observed/agent vs. noisy future).
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from config import ModelConfig


class SceneTokenizer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        f, d = config.num_features, config.d_model
        self.history_projection = nn.Linear(config.history_len, d, bias=False)   # one token per observed variate
        self.future_projection = nn.Linear(config.future_len, d, bias=False)     # one token per noisy-future variate
        self.agent_token = nn.Parameter(torch.empty(1, 1, 1, d))
        self.variate_embedding = nn.Embedding(f + 1, d)   # ids 0..F-1: features, F: agent
        self.type_embedding = nn.Embedding(2, d)          # 0: observed / agent, 1: noisy future
        for p in (self.agent_token, self.variate_embedding.weight, self.type_embedding.weight):
            nn.init.normal_(p, std=0.02)
        self.register_buffer("variate_ids", torch.tensor([f, *range(f), *range(f)]), persistent=False)
        self.register_buffer("type_ids", torch.tensor([0] * (f + 1) + [1] * f), persistent=False)

    def forward(self, history: Tensor, noisy_future: Tensor) -> Tensor:
        """history [B,N,T,F], noisy_future [B,N,S,F] -> tokens [B,N,2F+1,D]."""
        b, n = history.shape[:2]
        past = self.history_projection(history.transpose(-1, -2))
        future = self.future_projection(noisy_future.transpose(-1, -2))
        agents = self.agent_token.to(past.dtype).expand(b, n, -1, -1)
        tokens = torch.cat((agents, past, future), dim=2)
        roles = self.variate_embedding(self.variate_ids) + self.type_embedding(self.type_ids)
        return tokens + roles.to(tokens.dtype)[None, None]


def time_encoding(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal encoding [B] -> [B, dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    phase = t.float().unsqueeze(-1) * freqs
    return F.pad(torch.cat((phase.sin(), phase.cos()), dim=-1), (0, dim % 2))


def runway_embedding(config: ModelConfig) -> nn.Embedding | None:
    """Per-aircraft destination-runway embedding added to the condition (not to the tokens). ID 0 = unknown."""
    if config.num_runways == 0:
        return None
    emb = nn.Embedding(config.num_runways, config.d_model, padding_idx=0)
    nn.init.normal_(emb.weight, std=config.runway_embedding_std)
    with torch.no_grad():
        emb.weight[0].zero_()
    return emb
