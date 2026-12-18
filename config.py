"""Configuration for MAIFuser: model, training and sampling."""

import math
from dataclasses import dataclass

# Destination runways at JFK. ID 0 is "unknown" and has a zero embedding.
RUNWAYS = ("UNKNOWN", "22L", "22R", "31L", "31R")
RUNWAY_TO_ID = {name: i for i, name in enumerate(RUNWAYS)}
# Parallel runway pairs (IDs). Pairs on parallel approaches are exempt from separation inside the exclusion radius.
PARALLEL_RUNWAYS = {(1, 2), (2, 1), (3, 4), (4, 3)}
JFK_LAT_LON = (40.63992778, -73.77869167)


@dataclass(frozen=True)
class ModelConfig:
    history_len: int = 20                 # observed steps T
    future_len: int = 20                  # predicted steps S
    num_features: int = 3                 # F: latitude, longitude, altitude
    d_model: int = 256
    num_heads: int = 4
    d_ff: int = 1024
    num_layers: int = 3
    dropout: float = 0.01
    time_emb_scale: float = 1000.0        # flow time t in [0, 1] is scaled before the sinusoidal encoding
    num_runways: int = len(RUNWAYS)       # 0 disables runway conditioning
    runway_embedding_std: float = 0.01
    # Target representation: "last_observation" predicts the future as a standardized displacement from the
    # last observed position; "absolute" predicts normalized positions directly.
    trajectory_representation: str = "last_observation"
    target_mean: tuple[float, ...] | None = None   # displacement statistics (training split), needed for last_observation
    target_std: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        if self.trajectory_representation not in ("absolute", "last_observation"):
            raise ValueError("trajectory_representation must be 'absolute' or 'last_observation'")
        if self.trajectory_representation == "last_observation":
            if self.target_mean is None or self.target_std is None:
                raise ValueError("last_observation targets need target_mean and target_std")
            if len(self.target_mean) != self.num_features or len(self.target_std) != self.num_features:
                raise ValueError("target statistics must match num_features")
            if not all(math.isfinite(s) and s > 0 for s in self.target_std):
                raise ValueError("target_std must be positive")


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 256
    epochs: int = 200
    # (last epoch, learning rate): epochs 1-100 at 1e-4, 101-150 at 1e-5, 151-200 at 1e-6
    lr_schedule: tuple = ((100, 1e-4), (150, 1e-5), (200, 1e-6))
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    # Flow time t ~ sigmoid(N(logit_mean, logit_std)), clamped to [time_eps, 1 - time_eps]
    logit_mean: float = 0.0
    logit_std: float = 1.0
    time_eps: float = 1e-3
    loss_eps: float = 0.05                # floor on (1 - t) when converting the x-prediction to a velocity
    seed: int = 42
    validation_seed: int = 731

    def learning_rate(self, epoch: int) -> float:
        for last, lr in self.lr_schedule:
            if epoch <= last:
                return lr
        return self.lr_schedule[-1][1]


@dataclass(frozen=True)
class SamplingConfig:
    num_samples: int = 20                 # M joint scene samples
    steps: int = 20                       # Euler steps K
    temperature: float = 0.6              # scale of the initial Gaussian noise
    sampler_eps: float = 1e-3             # floor on (1 - t) in the ODE velocity
    sample_chunk_size: int = 4            # samples integrated together (memory)
    # Separation guidance (strength 0 disables it)
    guidance_strength: float = 0.3
    guidance_start: float = 0.3           # strength ramps linearly from 0 at this time to full strength at t = 1
    horizontal_min_nm: float = 3.0
    vertical_min_ft: float = 1000.0
    parallel_exclusion_nm: float = 10.0
    # Representative scene: medoid over the M samples, altitude weighted
    altitude_weight: float = 4.0
    # Position normalization (training split): physical = normalized * std + mean, in (deg, deg, ft)
    position_mean: tuple = (40.58632054840919, -73.63174657853723, 6790.567925595679)
    position_std: tuple = (0.2471525797004901, 0.28647917171502907, 5233.804373569996)

    def guidance_at(self, t: float) -> float:
        return self.guidance_strength * max(0.0, (t - self.guidance_start) / (1 - self.guidance_start))
