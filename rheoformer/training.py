"""Training loops shared by the training scripts."""

import time
from collections import deque

import numpy as np
import torch
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, TensorDataset

from .losses import LOSSES, relative_l2
from .metrics import relative_error_series


def _cycle(loader):
    while True:
        yield from loader


# ---------------------------------------------------------------------------
# Rheometric flows
# ---------------------------------------------------------------------------

def predict_rheometric(encoder, decoder, x, grid, batch_size=256):
    """x: standardized inputs [samples, res, c_in] (CPU tensor) -> standardized outputs."""
    encoder.eval()
    decoder.eval()
    device = grid.device
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i:i + batch_size].to(device)
            pos = grid.expand(xb.shape[0], -1, -1)
            out.append(decoder(encoder(torch.cat((xb, pos), dim=-1), pos), pos, pos).cpu())
    return torch.cat(out)


def fit_rheometric(encoder, decoder, x_train, y_train, grid, cfg, x_test=None, y_test=None, log=print):
    """Train on standardized tensors x [N, res, c_in], y [N, res, c_out].

    cfg (the `training:` section): batch_size, learning_rate, weight_decay, iters,
    scheduler {div_factor, pct_start, final_div_factor}, log_every.
    Encoder and decoder have separate Adam optimizers and OneCycle schedules.
    Returns the history [(iteration, train loss, test loss)].
    """
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=cfg["batch_size"], shuffle=True)
    sched = cfg["scheduler"]
    optimizers = [torch.optim.Adam(m.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
                  for m in (encoder, decoder)]
    schedulers = [OneCycleLR(o, max_lr=cfg["learning_rate"], total_steps=cfg["iters"],
                             div_factor=sched["div_factor"], pct_start=sched["pct_start"],
                             final_div_factor=sched["final_div_factor"]) for o in optimizers]
    device = grid.device
    history = []
    batches = _cycle(loader)
    t0 = time.time()
    for it in range(1, cfg["iters"] + 1):
        encoder.train()
        decoder.train()
        x, y = (t.to(device) for t in next(batches))
        pos = grid.expand(x.shape[0], -1, -1)
        loss = relative_l2(decoder(encoder(torch.cat((x, pos), dim=-1), pos), pos, pos), y)
        for o in optimizers:
            o.zero_grad()
        loss.backward()
        for o, s in zip(optimizers, schedulers):
            o.step()
            s.step()
        if it % cfg["log_every"] == 0 or it == cfg["iters"]:
            test_loss = float("nan")
            if x_test is not None:
                test_loss = relative_l2(predict_rheometric(encoder, decoder, x_test, grid), y_test).item()
            history.append((it, loss.item(), test_loss))
            log(f"iter {it:6d}  train loss {loss.item():.4e}  test loss {test_loss:.4e}  {time.time() - t0:.0f} s")
    return history


# ---------------------------------------------------------------------------
# Canonical 2D flows
# ---------------------------------------------------------------------------

def predict_flow2d(encoder, decoder, loader, device):
    """Standardized predictions and targets for every sample of a FlowDataset loader."""
    encoder.eval()
    decoder.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y, pos in loader:
            x, pos = x.to(device), pos.to(device)
            preds.append(decoder(encoder(x, pos), pos, y.shape[1], pos).cpu().numpy())
            targets.append(y.numpy())
    return np.concatenate(preds), np.concatenate(targets)


def fit_flow2d(encoder, decoder, train_loader, test_loader, stats, cfg, device, log=print):
    """Train as in the paper (Section III.B and SI Table S6).

    cfg (the `training:` section): iters, schedule_iters (OneCycle length, default iters),
    learning_rate, weight_decay, grad_clip, curriculum_ratio, curriculum_init, loss,
    eval_every. AdamW over all parameters; gradients of the encoder are clipped.
    During the first curriculum_ratio * schedule_iters iterations the loss is computed
    on a shortened output window that starts at curriculum_init frames.

    The test error is logged before training, after the first epoch and every
    eval_every iterations: per channel ||pred - gt|| / ||gt|| with one norm over the
    predicted frames and nodes (physical units), averaged over the test simulations
    (Fig. S13b). The logged train loss is the mean over the last epoch.
    Returns the history [(iteration, train loss, per-channel test error)].
    """
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    schedule_iters = cfg.get("schedule_iters", cfg["iters"])
    scheduler = OneCycleLR(optimizer, max_lr=cfg["learning_rate"], total_steps=schedule_iters,
                           div_factor=1e4, pct_start=0.3, final_div_factor=1e6)
    loss_fn = LOSSES[cfg["loss"]]
    curriculum_iters = int(cfg["curriculum_ratio"] * schedule_iters)
    out_steps = cfg["curriculum_init"]
    mean, std = stats["mean"], stats["std"]

    def test_error():
        pred, gt = predict_flow2d(encoder, decoder, test_loader, device)
        pred, gt = pred * std + mean, gt * std + mean
        s, c = gt.shape[0], gt.shape[-1]
        return relative_error_series(pred.reshape(s, -1, c), gt.reshape(s, -1, c)).mean(axis=0)

    epoch_iters = len(train_loader)
    recent = deque(maxlen=epoch_iters)
    history = [(0, float("nan"), test_error())]
    batches = _cycle(train_loader)
    t0 = time.time()
    for it in range(cfg["iters"]):
        encoder.train()
        decoder.train()
        x, y, pos = (t.to(device, non_blocking=True) for t in next(batches))
        z = encoder(x, pos)
        if it < curriculum_iters:
            progress = 2 * it / curriculum_iters
            out_steps += int(max(0.0, progress - 1.0) * (y.shape[1] - out_steps) / 2.0) * 2
            y = y[:, :out_steps]
        loss = loss_fn(decoder(z, pos, y.shape[1], pos), y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), cfg["grad_clip"])
        optimizer.step()
        scheduler.step()

        recent.append(loss.item())
        done = it + 1
        if done == epoch_iters or done % cfg["eval_every"] == 0 or done == cfg["iters"]:
            err = test_error()
            history.append((done, float(np.mean(recent)), err))
            log(f"iter {done:6d}  train loss {np.mean(recent):.4e}  test error "
                + " ".join(f"{e:.4f}" for e in err) + f"  {time.time() - t0:.0f} s")
    return history
