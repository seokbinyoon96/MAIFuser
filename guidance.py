"""Separation energy and the guidance step applied to the noisy state during sampling.

The energy of a joint scene sums, over aircraft pairs and future steps,
    (1 - d_h / 3 NM)_+^2 * (1 - d_v / 1000 ft)_+^2,
so it is positive only when a pair is inside both the horizontal and the vertical minimum.
Pairs landing on parallel runways are exempt while both are within 10 NM of the airport.
"""

import math

import torch
from torch import Tensor

from config import JFK_LAT_LON, PARALLEL_RUNWAYS, SamplingConfig

EARTH_RADIUS_NM = 6371008.8 / 1852


def parallel_pairs(runway_ids: Tensor) -> Tensor:
    """runway_ids [B,N] -> bool [B,P] for the upper-triangular pairs (i<j): both on parallel runways."""
    i, j = torch.triu_indices(runway_ids.size(1), runway_ids.size(1), 1, device=runway_ids.device)
    a, b = runway_ids[:, i], runway_ids[:, j]
    mask = torch.zeros_like(a, dtype=torch.bool)
    for p, q in PARALLEL_RUNWAYS:
        mask |= (a == p) & (b == q)
    return mask


def separation_energy(positions: Tensor, cfg: SamplingConfig, parallel: Tensor | None = None) -> Tensor:
    """positions [B,N,S,3] physical (deg, deg, ft) -> energy [B]."""
    b, n = positions.shape[:2]
    if n < 2:
        return positions.sum((1, 2, 3)) * 0
    i, j = torch.triu_indices(n, n, 1, device=positions.device)
    p, q = positions[:, i], positions[:, j]
    lat0, lon0 = math.radians(JFK_LAT_LON[0]), math.radians(JFK_LAT_LON[1])
    nm_per_degree = EARTH_RADIUS_NM * math.pi / 180
    dx = (p[..., 1] - q[..., 1]) * nm_per_degree * math.cos(lat0)     # local tangent plane at the airport
    dy = (p[..., 0] - q[..., 0]) * nm_per_degree
    horizontal = (dx.square() + dy.square() + 1e-18).sqrt()
    vertical = (p[..., 2] - q[..., 2]).abs()
    energy = ((1 - horizontal / cfg.horizontal_min_nm).clamp_min(0).square()
              * (1 - vertical / cfg.vertical_min_ft).clamp_min(0).square())
    if parallel is not None and cfg.parallel_exclusion_nm > 0:
        with torch.no_grad():   # distance of each aircraft from the airport (haversine)
            lat, lon = positions[..., 0].deg2rad(), positions[..., 1].deg2rad()
            hav = ((lat - lat0) / 2).sin().square() + lat.cos() * math.cos(lat0) * ((lon - lon0) / 2).sin().square()
            radius = 2 * EARTH_RADIUS_NM * torch.atan2(hav.clamp(0, 1).sqrt(), (1 - hav).clamp(0, 1).sqrt())
            exempt = parallel[:, :, None] & (torch.maximum(radius[:, i], radius[:, j]) <= cfg.parallel_exclusion_nm)
        energy = energy * (~exempt)
    return energy.sum((1, 2))


def guide(state: Tensor, clean_fn, cfg: SamplingConfig, strength: float, parallel: Tensor | None = None) -> Tensor:
    """One guidance step on the noisy state: differentiate the energy of the predicted clean scene,
    normalize the gradient by its largest entry per scene, and step against it.

    clean_fn(state) must return the predicted clean scene in physical units [B,N,S,3].
    """
    with torch.enable_grad():
        z = state.detach().requires_grad_(True)
        energy = separation_energy(clean_fn(z).double(), cfg, parallel)
        grad = torch.autograd.grad(energy.sum(), z)[0]
    norm = grad.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-8)
    return (z - strength * grad / norm).detach()
