# MAIFuser: Diffusion-Based Stochastic Multi-Agent Flight Trajectory Prediction with Safety Guidance

We introduce **MAIFuser**, a diffusion-based generative framework for stochastic multi-agent flight trajectory prediction with safety guidance. MAIFuser employs hierarchical attention to jointly model multimodal aircraft trajectories and incorporates separation requirements through gradient-based safety guidance at inference time.

[Project page](https://maifuser.github.io/)

## Overview

![MAIFuser architecture, trajectory generation, and gradient-based safety guidance](assets/overview.png)

## Safety Guidance Results

![Predicted flight paths and horizontal and vertical separation with and without safety guidance](assets/guidance_results.png)

The recorded aircraft pair maintains separation in (a) and violates it in (b). In these two test scenes, safety guidance reduces the number of predicted time steps with separation violations from 11 and 7, respectively, to zero.

## Requirements

Python 3.10+ and PyTorch 2.1+

```bash
pip install -r requirements.txt
```

## Inference

Use a trained checkpoint and place the input tensors on the same device as the model.

```python
from config import SamplingConfig
from model import load_checkpoint
from generate import sample, to_physical, scene_medoid

# history: [B, N, T, 3] normalized (lat, lon, alt); runway_ids: [B, N] long (0 = unknown, see config.RUNWAYS)
model = load_checkpoint("runs/maifuser/best.pt", "cuda")
samples = sample(model, history, runway_ids, SamplingConfig())   # [M, B, N, S, 3], normalized
physical = to_physical(samples, SamplingConfig())                 # degrees, degrees, feet
medoid, index = scene_medoid(physical)                            # one generated scene per input scene
```

Set `SamplingConfig(guidance_strength=0)` to disable safety guidance.

## Training

Compute `target_mean` and `target_std` from training displacement vectors relative to the last observed position.
Provide training and validation data loaders that yield dicts with `history` [B,N,T,3], `future` [B,N,S,3] and `runway_ids`
[B,N]. Every batch must use one N for all its scenes.

```python
from config import ModelConfig, TrainConfig
from model import MAIFuser
from train import train

model = MAIFuser(ModelConfig(target_mean=target_mean, target_std=target_std)).cuda()
train(model, train_loader, val_loader, TrainConfig(), out_dir="runs/maifuser")
```

## Files

```text
config.py      Model, training, and sampling settings
embedding.py   Scene tokenization and time and runway embeddings
block.py       Multivariate and agent attention blocks
model.py       MAIFuser architecture and checkpoint loading
train.py       Conditional flow matching and training loop
guidance.py    Separation energy and safety guidance
generate.py    Euler ODE sampling and scene medoid selection
```

## License

MAIFuser is released under the MIT License. [See further details](LICENSE).
