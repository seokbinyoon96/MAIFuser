"""Train MAIFuser with conditional flow matching.

    model = MAIFuser(ModelConfig(target_mean=..., target_std=...))
    train(model, train_loader, val_loader, TrainConfig(), out_dir="runs/maifuser")

Each loader yields dicts with history [B,N,T,F] and future [B,N,S,F] (normalized positions) and,
for a runway-conditioned model, runway_ids [B,N] (long, 0 = unknown). All scenes of a batch have
the same number of aircraft N.

Path: z_t = (1 - t) * eps + t * x, eps ~ N(0, I), t=0 noise, t=1 data. Only the future is noised;
the observed history is the condition. The network predicts the clean future x_hat (x-prediction)
and is trained with the velocity loss: both the target velocity (x - z_t) and the predicted
velocity (x_hat - z_t) are divided by max(1 - t, loss_eps), summed over S and F, averaged over B and N.
"""

import json
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch

from config import TrainConfig
from model import MAIFuser, encode_future, save_checkpoint


def sample_time(batch_size: int, cfg: TrainConfig, device) -> torch.Tensor:
    t = (torch.randn(batch_size, device=device) * cfg.logit_std + cfg.logit_mean).sigmoid()
    return t.clamp(cfg.time_eps, 1 - cfg.time_eps)


def cfm_loss(model: MAIFuser, history, future, cfg: TrainConfig, runway_ids=None) -> torch.Tensor:
    x = encode_future(history, future, model.config)
    t = sample_time(x.size(0), cfg, x.device)
    noise = torch.randn_like(x)
    tb = t.view(-1, 1, 1, 1)
    z = (1 - tb) * noise + tb * x
    x_hat = model(history, z, t, runway_ids)
    denominator = (1 - tb).clamp_min(cfg.loss_eps)
    error = (x_hat - z) / denominator - (x - z) / denominator
    return error.float().square().mean() * x.size(-2) * x.size(-1)


def run_epoch(model, loader, cfg: TrainConfig, optimizer=None, ema=None) -> float:
    device = next(model.parameters()).device
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = cfm_loss(model, batch["history"], batch["future"], cfg, batch.get("runway_ids"))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for avg, p in zip(ema.parameters(), model.parameters()):
                    avg.lerp_(p, 1 - cfg.ema_decay)
                for avg, buf in zip(ema.buffers(), model.buffers()):
                    avg.copy_(buf)
        n = batch["history"].size(0) * batch["history"].size(1)
        total += loss.item() * n
        count += n
    return total / count


def train(model: MAIFuser, train_loader, val_loader, cfg: TrainConfig = TrainConfig(), out_dir="runs/maifuser"):
    """AdamW with a step learning-rate schedule, gradient clipping and an EMA copy of the weights.

    Validation uses the EMA weights with fixed time/noise draws. Saves last.pt every epoch and best.pt
    at the lowest validation loss; sampling should load the EMA weights (load_checkpoint does by default).
    """
    torch.manual_seed(cfg.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate(1), weight_decay=cfg.weight_decay)
    (out / "config.json").write_text(json.dumps(dict(model=asdict(model.config), train=asdict(cfg)), indent=2))
    best = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        start = time.time()
        for group in optimizer.param_groups:
            group["lr"] = cfg.learning_rate(epoch)
        if hasattr(getattr(train_loader, "batch_sampler", None), "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        model.train()
        train_loss = run_epoch(model, train_loader, cfg, optimizer, ema)
        with torch.no_grad(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(cfg.validation_seed)
            val_loss = run_epoch(ema, val_loader, cfg)
        save_checkpoint(out / "last.pt", model, ema, epoch=epoch, optimizer=optimizer.state_dict())
        if val_loss < best:
            best = val_loss
            save_checkpoint(out / "best.pt", model, ema, epoch=epoch)
        row = dict(epoch=epoch, lr=cfg.learning_rate(epoch), train_loss=train_loss, val_loss=val_loss, best=best,
                   seconds=round(time.time() - start, 1))
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    return ema
