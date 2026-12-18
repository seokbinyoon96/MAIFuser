"""Sample joint future scenes with MAIFuser, optionally with separation guidance, and pick a representative.

    model = load_checkpoint("best.pt", "cuda")
    samples = sample(model, history, runway_ids)                     # [M,B,N,S,3] normalized
    physical = to_physical(samples, SamplingConfig())                # deg, deg, ft
    medoid, index = scene_medoid(physical)                           # [B,N,S,3]

Sampling integrates dz/dt = (x_hat - z) / max(1 - t, eps) from t=0 (noise scaled by the temperature)
to t=1 with Euler steps. With guidance, each step first moves the noisy state down the gradient of
the separation energy of the predicted clean scene. The representative is the scene medoid: the one
generated scene (never a mix of samples) closest to the other samples, with altitude weighted.
"""

import torch
from torch import Tensor

from config import SamplingConfig
from guidance import guide, parallel_pairs
from model import MAIFuser, decode_future

EARTH_RADIUS_M = 6371008.8
METERS_PER_FOOT = 0.3048


def to_physical(x: Tensor, cfg: SamplingConfig) -> Tensor:
    """Normalized positions -> (latitude deg, longitude deg, altitude ft)."""
    return x * x.new_tensor(cfg.position_std) + x.new_tensor(cfg.position_mean)


@torch.no_grad()
def sample(model: MAIFuser, history: Tensor, runway_ids: Tensor | None = None,
           cfg: SamplingConfig = SamplingConfig(), generator: torch.Generator | None = None) -> Tensor:
    """history [B,N,T,F] normalized, runway_ids [B,N] -> samples [M,B,N,S,F] normalized absolute positions."""
    mc = model.config
    b, n = history.shape[:2]
    noise = cfg.temperature * torch.randn((cfg.num_samples, b, n, mc.future_len, mc.num_features),
                                          device=history.device, dtype=history.dtype, generator=generator)
    dt = 1.0 / cfg.steps
    out = []
    for chunk in noise.split(cfg.sample_chunk_size):
        k = chunk.size(0)
        cond = history.repeat(k, 1, 1, 1)                     # [k*B,N,T,F], sample-major
        ids = None if runway_ids is None else runway_ids.repeat(k, 1)
        parallel = None if ids is None else parallel_pairs(ids)
        z = chunk.reshape(k * b, n, mc.future_len, mc.num_features)
        for step in range(cfg.steps):
            time = step * dt
            t = torch.full((k * b,), time, device=z.device)
            strength = cfg.guidance_at(time)
            if strength > 0 and n > 1:
                clean = lambda s: to_physical(decode_future(cond, model(cond, s, t, ids), mc).double(), cfg)
                z = guide(z, clean, cfg, strength, parallel)
            x_hat = model(cond, z, t, ids)
            z = z + dt * (x_hat - z) / (1 - t.view(-1, 1, 1, 1)).clamp_min(cfg.sampler_eps)
        out.append(decode_future(cond, z, mc).reshape(k, b, n, mc.future_len, mc.num_features))
    return torch.cat(out)


def scene_medoid(samples: Tensor, altitude_weight: float = 4.0) -> tuple[Tensor, Tensor]:
    """samples [M,B,N,S,3] physical -> (medoid [B,N,S,3], index [B]).

    Distance between two scenes: Frobenius norm over aircraft, steps and coordinates, with the horizontal
    position as sea-level Earth-centred xyz (m) and the altitude (m) multiplied by altitude_weight.
    """
    x = samples.double()
    lat, lon = x[..., 0].deg2rad(), x[..., 1].deg2rad()
    xyz = EARTH_RADIUS_M * torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), -1)
    metric = torch.cat((xyz, x[..., 2:] * METERS_PER_FOOT * altitude_weight), -1)
    score = torch.stack([(metric - metric[j]).flatten(2).norm(dim=-1) for j in range(len(metric))], 1).sum(1)  # [M,B]
    index = score.argmin(0)
    return samples[index, torch.arange(samples.size(1), device=samples.device)], index
