# MAIFuser: Diffusion-Based Stochastic Multi-Agent Flight Trajectory Prediction with Safety Guidance

Multi-aircraft trajectory prediction with conditional flow matching and separation guidance.
MAIFuser generates joint future scenes for all aircraft in the airspace. During sampling, a
separation-energy guidance step steers the scenes away from losses of separation.

## Files

| File | Contents |
|---|---|
| `config.py` | Model, training and sampling settings |
| `embedding.py` | Scene tokenizer (agent + observed + noisy-future variate tokens), time and runway embeddings |
| `block.py` | MAIFuser block: multivariate attention (MMA) → agent attention (AA) → FFN, AdaLN-Zero; final MMA block |
| `model.py` | The MAIFuser network, target representation (displacement from the last observation), checkpoints |
| `train.py` | Conditional flow-matching loss (x-prediction, velocity loss) and the training loop (EMA, LR schedule) |
| `guidance.py` | Separation energy (3 NM / 1000 ft) and the guidance step on the noisy state |
| `generate.py` | Euler ODE sampling with separation guidance; scene medoid |

## Usage

```python
import torch
from config import ModelConfig, SamplingConfig
from model import MAIFuser, load_checkpoint
from generate import sample, to_physical, scene_medoid

# history: [B, N, T, 3] normalized (lat, lon, alt); runway_ids: [B, N] long (0 = unknown, see config.RUNWAYS)
model = load_checkpoint("best.pt", "cuda")
samples = sample(model, history, runway_ids, SamplingConfig())   # [M, B, N, S, 3], normalized
physical = to_physical(samples, SamplingConfig())                 # degrees, degrees, feet
medoid, index = scene_medoid(physical)                            # one generated scene per input scene
```

Training needs data loaders that yield dicts with `history` [B,N,T,3], `future` [B,N,S,3] and `runway_ids`
[B,N]. Every batch must use one N for all its scenes.

```python
from config import ModelConfig, TrainConfig
from model import MAIFuser
from train import train

model = MAIFuser(ModelConfig(target_mean=..., target_std=...)).cuda()   # displacement statistics of the training split
train(model, train_loader, val_loader, TrainConfig(), out_dir="runs/maifuser")
```

`SamplingConfig(guidance_strength=0)` disables guidance.

## Requirements

Python 3.10+, PyTorch 2.1+ (`pip install -r requirements.txt`).
