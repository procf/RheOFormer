"""Training-step time, inference time and peak GPU memory of a 2D RheOFormer (SI Table S6).

    python experiments/computational_cost/measure_flow2d.py \
        --checkpoint checkpoints/flow2d/contraction_oldroydb_N32.pt \
        --out results/numbers/cost_contraction_oldroydb_N32.json

Uses the model, data, loss and optimizer of the release code (rheoformer/), on one GPU:
- Training: the training step of rheoformer.training.fit_flow2d (AdamW, OneCycleLR,
  Eq. (5) loss, encoder gradient clipping), batch size of the config, at the full output
  window (after the curriculum) and at the curriculum start (curriculum_init frames).
  10 warm-up + 200 timed steps, fresh weights (training from scratch), no evaluation.
  Reported: seconds per step, peak memory, and steps x seconds per step for the config's
  iteration count (an estimate of C_train without data loading and periodic evaluation;
  the published C_train is the wall time of complete runs, see tables/tableS6.py).
- Inference: the checkpoint's weights, eval mode, no_grad, batch 1. All test simulations
  (the split's "test" list) are standardized and moved to the GPU first, so data loading
  is excluded. After 12 warm-up calls, every test simulation is timed separately
  (torch.cuda.synchronize() before and after encoder + full decoder rollout), 5 times
  over the test set; mean and standard deviation over all calls.
Peak memory: torch.cuda.max_memory_allocated() after reset_peak_memory_stats(), starting from
an emptied cache. It includes the resident weights and the cuBLAS workspace (about 64 MiB),
which PyTorch allocates through its caching allocator.

Precision: TF32 matrix products by default, as for the published numbers (--no_tf32 for
plain fp32). Every published cost number was measured on one NVIDIA H200 with TF32.
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, REPO)
from rheoformer.flows2d import FlowDataset, read_split  # noqa: E402
from rheoformer.losses import LOSSES  # noqa: E402
from rheoformer.models import build_flow2d_model, count_parameters  # noqa: E402
from rheoformer.utils import load_checkpoint, set_seed  # noqa: E402

MiB = 2 ** 20


def fresh_memory():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def train_cost(cfg, train_set, out_frames, device, warmup=10, steps=200):
    """Seconds per training step and peak memory with `out_frames` predicted frames."""
    tc = cfg["training"]
    set_seed(tc["seed"])
    fresh_memory()
    encoder, decoder = (m.to(device) for m in build_flow2d_model(cfg["model"], cfg["data"]["tw"]))
    loader = DataLoader(train_set, batch_size=tc["batch_size"], shuffle=True, num_workers=tc["num_workers"],
                        pin_memory=True, persistent_workers=True)
    # Same optimizer, schedule, loss and clipping as rheoformer.training.fit_flow2d.
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()),
                                  lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    scheduler = OneCycleLR(optimizer, max_lr=tc["learning_rate"], total_steps=tc["iters"],
                           div_factor=1e4, pct_start=0.3, final_div_factor=1e6)
    loss_fn = LOSSES[tc["loss"]]
    batches = iter(())
    encoder.train()
    decoder.train()
    for step in range(warmup + steps):
        if step == warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        try:
            x, y, pos = next(batches)
        except StopIteration:
            batches = iter(loader)
            x, y, pos = next(batches)
        x, y, pos = (t.to(device, non_blocking=True) for t in (x, y[:, :out_frames], pos))
        loss = loss_fn(decoder(encoder(x, pos), pos, y.shape[1], pos), y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), tc["grad_clip"])
        optimizer.step()
        scheduler.step()
        loss.item()  # the training loop reads the loss every step (logging)
    torch.cuda.synchronize()
    s_per_step = (time.perf_counter() - t0) / steps
    result = dict(out_frames=int(out_frames), batch_size=tc["batch_size"], steps_timed=steps,
                  s_per_step=s_per_step, estimated_train_h=s_per_step * tc["iters"] / 3600,
                  peak_alloc_MiB=torch.cuda.max_memory_allocated() / MiB,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved() / MiB)
    del encoder, decoder, optimizer, scheduler, loader, batches, x, y, pos, loss
    fresh_memory()
    return result


def inference_cost(ckpt, test_set, device, repeats=5):
    """Milliseconds per query (batch 1, full trajectory) and peak memory."""
    cfg = ckpt["config"]
    fresh_memory()
    encoder, decoder = build_flow2d_model(cfg["model"], cfg["data"]["tw"])
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder, decoder = encoder.to(device).eval(), decoder.to(device).eval()
    samples = []
    for i in range(len(test_set)):
        x, y, pos = test_set[i]
        samples.append((torch.from_numpy(x)[None].to(device), torch.from_numpy(pos)[None].to(device), y.shape[0]))
    times = []
    with torch.no_grad():
        for x, pos, n_out in samples[:3] * 4:  # warm-up: cudnn autotuning, allocator
            decoder(encoder(x, pos), pos, n_out, pos)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeats):
            for x, pos, n_out in samples:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                decoder(encoder(x, pos), pos, n_out, pos)
                torch.cuda.synchronize()
                times.append(1e3 * (time.perf_counter() - t0))
    result = dict(batch_size=1, test_samples=len(samples), repeats=repeats, out_frames=int(samples[0][2]),
                  nodes=int(samples[0][0].shape[2]), ms_mean=float(np.mean(times)), ms_std=float(np.std(times)),
                  ms_min=float(np.min(times)), ms_max=float(np.max(times)),
                  peak_alloc_MiB=torch.cuda.max_memory_allocated() / MiB,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved() / MiB)
    del encoder, decoder, samples
    fresh_memory()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="release checkpoint (checkpoints/flow2d/<id>.pt)")
    parser.add_argument("--out", required=True, help="output JSON")
    parser.add_argument("--data_root", default=os.path.join(REPO, "data"))
    parser.add_argument("--no_tf32", action="store_true", help="plain fp32 matrix products")
    args = parser.parse_args()

    tf32 = not args.no_tf32
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.multiprocessing.set_sharing_strategy("file_system")
    device = torch.device("cuda")

    ckpt = load_checkpoint(args.checkpoint)
    cfg, stats = ckpt["config"], ckpt["normalization"]
    data = cfg["data"]
    train_set = FlowDataset(read_split(args.data_root, data["split"], "train"), data["tw"], data["interval"])
    test_set = FlowDataset(read_split(args.data_root, data["split"], "test"), data["tw"], data["interval"],
                           stats=stats)
    full = train_set.fields.shape[1] - data["tw"]

    result = dict(model=cfg["name"], n_train=len(train_set), iters=cfg["training"]["iters"],
                  parameters=count_parameters(*build_flow2d_model(cfg["model"], data["tw"])),
                  precision="tf32" if tf32 else "fp32", gpu=torch.cuda.get_device_name(0),
                  torch=torch.__version__, slurm_job=os.environ.get("SLURM_JOB_ID"))
    result["inference"] = inference_cost(ckpt, test_set, device)
    result["train_full_window"] = train_cost(cfg, train_set, full, device)
    result["train_curriculum_start"] = train_cost(cfg, train_set, cfg["training"]["curriculum_init"], device)
    print(json.dumps(result, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
