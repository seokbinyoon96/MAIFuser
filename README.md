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

| File | Contents |
|---|---|
| `config.py` | Model, training and sampling settings |
| `embedding.py` | Scene tokenizer (agent + observed + noisy-future variate tokens), time and runway embeddings |
| `block.py` | MAIFuser block: multivariate attention (MMA) → agent attention (AA) → FFN, AdaLN-Zero; final MMA block |
| `model.py` | The MAIFuser network, target representation (displacement from the last observation), checkpoints |
| `train.py` | Conditional flow-matching loss (x-prediction, velocity loss) and the training loop (EMA, LR schedule) |
| `guidance.py` | Separation energy (3 NM / 1000 ft) and the guidance step on the noisy state |
| `generate.py` | Euler ODE sampling with separation guidance; scene medoid |
