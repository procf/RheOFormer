"""Measure the training and inference cost of the Table S4 models on one GPU.

Inference: one prediction (batch 1) of a T3 GRF input already standardized and on the GPU,
forward pass + de-standardization between torch.cuda.synchronize() calls, eval mode,
no_grad; 5 warm-up + 10 timed calls; mean and std in ms. Batch 20 is also recorded.
Training: 20 warm-up + 200 timed steps of each model's own training step (optimizer, batch
size and loss of its recipe) on GRF training inputs; the training time is the step time
times the iterations of a full N_train = 1000 run (RheOFormer 10,001; FNOs 1000 epochs x 45
batches; DeepONet 50,000), i.e. without periodic validation and checkpoint writing.
TF32 matrix products on. Every model runs in a fresh process.

The published values (Table S4) were measured on one NVIDIA H200 with PyTorch 2.2.2;
results/numbers/tableS4_timing.json holds them. The RheOFormer step measured there also
contained the derivative term of the original 1D training loss (weight 1e-3), which the
release omits; it is a small part of the step.

    python experiments/neural_operator_baselines/timing.py --out results/numbers/tableS4_timing_remeasured.json
"""

import argparse
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # data generation only; keeps JAX off the GPU being timed
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from models import VARIANTS, Predictor, batch_relative_l2, build, real_parameters  # noqa: E402
from rheoformer import rheometric  # noqa: E402
from rheoformer.losses import relative_l2  # noqa: E402
from rheoformer.models import build_rheometric_model  # noqa: E402
from rheoformer.utils import load_checkpoint  # noqa: E402

MODELS = {"rheoformer": 10001, "fno_ref1": 1000 * 45, "fno_pm": 1000 * 45, "deeponet_pm": 50000}


def timeit(f, n_warm=5, n_run=10):
    for _ in range(n_warm):
        f()
    times = []
    for _ in range(n_run):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        f()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return 1e3 * float(np.mean(times)), 1e3 * float(np.std(times, ddof=1))


def measure(name, ckpt_dir, dev):
    u_test, _ = rheometric.tevp_grf(rheometric.split_keys(0, 20), 500, 10.0)
    u_train, y_train = rheometric.tevp_grf(rheometric.split_keys(15, 100), 500, 10.0)
    path = os.path.join(ckpt_dir, f"{name}_N1000_seed0.pt")
    rec = {"model": name, "checkpoint": os.path.relpath(path, REPO)}
    torch.manual_seed(0)

    if name == "rheoformer":
        ckpt = load_checkpoint(path)
        cfg, norm = ckpt["config"], {k: torch.tensor(v, device=dev) for k, v in ckpt["normalization"].items()}
        encoder, decoder = (m.to(dev).eval() for m in build_rheometric_model(cfg["model"], 500))
        encoder.load_state_dict(ckpt["encoder"])
        decoder.load_state_dict(ckpt["decoder"])
        grid = torch.linspace(0, 10.0, 500, device=dev).reshape(1, 500, 1)
        xn = (torch.tensor(u_test, device=dev) - norm["x_mean"]) / norm["x_std"]
        rec["real_parameters"] = sum(real_parameters(m) for m in (encoder, decoder))

        def infer(b):
            pos = grid.expand(b, -1, -1)
            x = torch.cat((xn[:b], pos), -1)

            def f():
                with torch.no_grad():
                    return decoder(encoder(x, pos), pos, pos) * norm["y_std"] + norm["y_mean"]
            return f

        enc2, dec2 = (m.to(dev) for m in build_rheometric_model(cfg["model"], 500))
        t = cfg["training"]
        opts = [torch.optim.Adam(m.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"]) for m in (enc2, dec2)]
        scheds = [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=t["learning_rate"], total_steps=t["iters"],
                                                      div_factor=t["scheduler"]["div_factor"],
                                                      pct_start=t["scheduler"]["pct_start"],
                                                      final_div_factor=t["scheduler"]["final_div_factor"]) for o in opts]
        x_tr = (torch.tensor(u_train, device=dev) - norm["x_mean"]) / norm["x_std"]
        y_tr = (torch.tensor(y_train, device=dev) - norm["y_mean"]) / norm["y_std"]
        batch = t["batch_size"]

        def step():
            idx = torch.randint(0, len(x_tr), (batch,), device=dev)
            pos = grid.expand(batch, -1, -1)
            loss = relative_l2(dec2(enc2(torch.cat((x_tr[idx], pos), -1), pos), pos, pos), y_tr[idx])
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o, s in zip(opts, scheds):
                o.step()
                s.step()
            loss.item()
    else:
        p = Predictor(path, dev)
        x_in = p.prepare(u_test)
        rec["real_parameters"] = real_parameters(p.model)

        def infer(b):
            return lambda: p.forward(x_in[:b])

        net = build(name).to(dev)
        x_tr, y_tr = p.prepare(u_train), torch.tensor(y_train, device=dev)
        if VARIANTS[name]["family"] == "fno":
            batch = 20
            y_tr = (y_tr - p.norm["y_mean"]) / p.norm["y_std"]
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)

            def step():
                idx = torch.randint(0, len(x_tr), (batch,), device=dev)
                loss = batch_relative_l2(net(x_tr[idx]), y_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss.item()
        else:
            batch, res = 10000, y_tr.shape[1]
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, betas=(0.99, 0.999), eps=1e-7)
            w = torch.tensor([100.0, 1.0], device=dev, requires_grad=True)
            w_opt = torch.optim.Adam([w], lr=0.005, eps=1e-7, maximize=True)

            def step():
                rows = torch.randperm(len(x_tr) * res, device=dev)[:batch]
                s, k = rows // res, rows % res
                pr, target = net(x_tr[s], p.t[k], paired=True), y_tr[s, k]
                loss = w[0] ** 2 * ((target[:, 0] - pr[:, 0]) ** 2).mean() + w[1] ** 2 * ((target[:, 1] - pr[:, 1]) ** 2).mean()
                opt.zero_grad()
                w_opt.zero_grad()
                loss.backward()
                opt.step()
                w_opt.step()
                loss.item()

    for b in (1, 20):
        rec[f"inference_bs{b}_ms"], rec[f"inference_bs{b}_ms_std"] = timeit(infer(b))
    for i in range(220):
        if i == 20:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        step()
    torch.cuda.synchronize()
    rec.update(train_batch=batch, train_s_per_step=(time.perf_counter() - t0) / 200, train_iters_full_run=MODELS[name])
    rec["train_time_full_run_s"] = rec["train_s_per_step"] * MODELS[name]
    rec.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", default=os.path.join(REPO, "checkpoints", "baselines"))
    parser.add_argument("--out", default=os.path.join(REPO, "results", "numbers", "tableS4_timing_remeasured.json"))
    parser.add_argument("--model", choices=sorted(MODELS), help="measure one model (used internally)")
    args = parser.parse_args()

    if args.model is None:  # one fresh process per model
        records = []
        for name in MODELS:
            out = subprocess.run([sys.executable, os.path.abspath(__file__), "--model", name,
                                  "--checkpoints", args.checkpoints], check=True, capture_output=True, text=True).stdout
            records.append(json.loads(out.strip().splitlines()[-1]))
            print(name, records[-1]["inference_bs1_ms"], "ms,", records[-1]["train_time_full_run_s"], "s", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(records, f, indent=1)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(json.dumps(measure(args.model, args.checkpoints, torch.device("cuda"))))


if __name__ == "__main__":
    main()
