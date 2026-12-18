"""MAIFuser: a conditional flow-matching denoiser over joint multi-aircraft future scenes.

    model = MAIFuser(ModelConfig(...))
    x_hat = model(history, noisy_future, t, runway_ids)

history [B,N,T,F] and noisy_future [B,N,S,F] are normalized; t in [0,1] is the flow time
(t=0 noise, t=1 data). The output is the predicted clean future in the target representation
(x-prediction). All aircraft of a batch share the same N; N may change between batches.
"""

from dataclasses import asdict, fields

import torch
from torch import Tensor, nn

from block import FinalMMABlock, MAIFuserBlock, modulate
from config import ModelConfig
from embedding import SceneTokenizer, runway_embedding, time_encoding


class MAIFuser(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.runway_embedding = runway_embedding(config)
        self.tokenizer = SceneTokenizer(config)
        self.blocks = nn.ModuleList(MAIFuserBlock(d, config.num_heads, config.d_ff, config.dropout)
                                    for _ in range(config.num_layers))
        self.final_mma = FinalMMABlock(d, config.num_heads, config.dropout)
        # Decoder: AdaLN (shift, scale) on the F future tokens, then a per-token MLP to the S future steps
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.modulation_out = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.head_out = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, d // 2), nn.GELU(),
                                      nn.Linear(d // 2, config.future_len))
        for layer in (self.modulation_out[-1], self.head_out[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def condition(self, t: Tensor, runway_ids: Tensor | None, dtype) -> Tensor:
        """Flow time (+ per-aircraft runway) -> AdaLN condition [B,D] or [B,N,D]."""
        c = time_encoding(t * self.config.time_emb_scale, self.config.d_model).to(dtype)
        if self.runway_embedding is not None:
            if runway_ids is None:
                raise ValueError("this model is runway-conditioned: pass runway_ids [B,N] (0 = unknown)")
            c = c[:, None, :] + self.runway_embedding(runway_ids).to(dtype)
        return c

    def forward(self, history: Tensor, noisy_future: Tensor, t, runway_ids: Tensor | None = None) -> Tensor:
        cfg = self.config
        b = history.size(0)
        t = torch.as_tensor(t, device=history.device, dtype=torch.float32)
        t = t.expand(b) if t.ndim == 0 else t
        tokens = self.tokenizer(history, noisy_future)
        cond = self.condition(t, runway_ids, tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens, cond)
        tokens = self.final_mma(tokens, cond)

        future_tokens = tokens[:, :, 1 + cfg.num_features:]          # decode only the F future tokens
        shift, scale = self.modulation_out(cond).chunk(2, dim=-1)
        if shift.ndim == 2:
            shift, scale = shift[:, None], scale[:, None]
        future_tokens = modulate(self.norm_out(future_tokens), shift[:, :, None], scale[:, :, None])
        return self.head_out(future_tokens).transpose(-1, -2).contiguous()   # [B,N,S,F]


# ---- target representation -------------------------------------------------------------------------------

def encode_future(history: Tensor, future: Tensor, config: ModelConfig) -> Tensor:
    """Normalized absolute future -> model target (standardized displacement from the last observation)."""
    if config.trajectory_representation == "absolute":
        return future
    displacement = future - history[..., -1:, :]
    return (displacement - future.new_tensor(config.target_mean)) / future.new_tensor(config.target_std)


def decode_future(history: Tensor, target: Tensor, config: ModelConfig) -> Tensor:
    """Model target -> normalized absolute future."""
    if config.trajectory_representation == "absolute":
        return target
    displacement = target * target.new_tensor(config.target_std) + target.new_tensor(config.target_mean)
    return history[..., -1:, :] + displacement


# ---- checkpoints -------------------------------------------------------------------------------------------

def save_checkpoint(path, model: MAIFuser, ema: MAIFuser, **extra):
    torch.save({"model_config": asdict(model.config), "model": model.state_dict(),
                "ema": ema.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu", use_ema: bool = True) -> MAIFuser:
    """Build the model from a checkpoint and load its (EMA) weights."""
    state = torch.load(path, map_location=device, weights_only=False)
    known = {f.name for f in fields(ModelConfig)}
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in state["model_config"].items() if k in known}
    model = MAIFuser(ModelConfig(**cfg)).to(device)
    key = ("ema" if "ema" in state else "ema_state_dict") if use_ema else ("model" if "model" in state else "model_state_dict")
    model.load_state_dict(state[key])
    return model.eval()
