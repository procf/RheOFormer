"""Train an FNO or DeepONet baseline of Table S4 on the TEVP rheometric task.

Training data are the RheOFormer TEVP training set (configs/rheometric/tevp.yaml: GRF
inputs from JAX seed 15, n_train samples). The last 10 % of it is held out for
validation and never trained on; the state with the lowest validation error (E_c in
physical units, averaged over samples and channels) is kept.

Recipes (Ref. 1)
  fno_ref1, fno_pm  Adam (lr 1e-3, weight decay 1e-4), cosine learning-rate decay stepped
                    every batch, batches of 20 samples, validation every epoch;
                    loss = relative L2 norm of the whole standardized batch (Ref. 1), or with
                    --loss eq5 the RheOFormer loss of Eq. (5) (SI Section C, fno_pm only).
                    Epochs: fno_ref1 1000 (N = 1000) and 500 (N = 250); fno_pm 1000.
  deeponet_pm       Adam (lr 1e-3, beta1 0.99, eps 1e-7), 50,000 iterations on random batches
                    of 10,000 (sample, time) points, validation every 500 iterations;
                    loss = w0^2 MSE(lambda) + w1^2 MSE(sigma12) in physical units with
                    self-adaptive weights w (initially [100, 1]) updated by gradient ascent
                    (Adam, lr 0.005).

    python experiments/neural_operator_baselines/train.py --variant fno_pm --n_train 1000 --seed 0 \
        --out checkpoints/baselines/fno_pm_N1000_seed0.pt

Table S4 uses seeds 0, 1, 2 and n_train 1000 and 250 for every variant.
TF32 matrix products are enabled, as in the original runs.
"""

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from models import VARIANTS, batch_relative_l2, build, lr_steps, real_parameters, sensor_index  # noqa: E402
from rheoformer import rheometric  # noqa: E402
from rheoformer.losses import relative_l2  # noqa: E402
from rheoformer.metrics import relative_error_series  # noqa: E402
from rheoformer.utils import load_config, set_seed  # noqa: E402


def train_fno(variant, loss_name, u, y, t, n_fit, epochs, device, log):
    v = VARIANTS[variant]
    x = np.concatenate([u, np.broadcast_to(t[None, :, None], u.shape)], -1)  # [gdot, t]
    # Per-channel standardization with statistics of the fitting part.
    norm = {"x_mean": x[:n_fit].reshape(-1, 2).mean(0), "x_std": x[:n_fit].reshape(-1, 2).std(0),
            "y_mean": y[:n_fit].reshape(-1, 2).mean(0), "y_std": y[:n_fit].reshape(-1, 2).std(0)}
    tens = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=device)  # noqa: E731
    xn = (tens(x) - tens(norm["x_mean"])) / tens(norm["x_std"])
    yn = (tens(y) - tens(norm["y_mean"])) / tens(norm["y_std"])
    x_fit, y_fit, x_val = xn[:n_fit], yn[:n_fit], xn[n_fit:]

    model = build(variant).to(device)
    batch = 20
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=lr_steps(epochs, n_fit, batch, v["ref1_schedule"]))
    loss_fn = relative_l2 if loss_name == "eq5" else batch_relative_l2
    best = (np.inf, None, 0)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_fit, device=device)
        for i in range(0, n_fit, batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(x_fit[idx]), y_fit[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            pred = (model(x_val) * tens(norm["y_std"]) + tens(norm["y_mean"])).cpu().numpy()
        err = relative_error_series(pred, y[n_fit:]).mean()
        if err < best[0]:
            best = (err, copy.deepcopy(model.state_dict()), epoch)
        if epoch % 100 == 0:
            log(f"epoch {epoch}: train loss {loss.item():.4e}, validation E {err:.4f}, best {best[0]:.4f}")
    return model, best, norm


def train_deeponet(variant, u, y, t, n_fit, device, log):
    v = VARIANTS[variant]
    res = len(t)
    tg = torch.tensor(t, dtype=torch.float32, device=device).reshape(res, 1)
    sensors = sensor_index(v["n_sensors"], res).to(device)
    u_all = torch.tensor(u, device=device)[:, sensors, 0]
    u_fit, u_val = u_all[:n_fit], u_all[n_fit:]
    y_fit = torch.tensor(y[:n_fit], device=device)

    model = build(variant).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.99, 0.999), eps=1e-7)
    w = torch.tensor([100.0, 1.0], device=device, requires_grad=True)
    w_opt = torch.optim.Adam([w], lr=0.005, betas=(0.9, 0.999), eps=1e-7, maximize=True)
    best = (np.inf, None, 0)
    for it in range(1, v["iters"] + 1):
        model.train()
        rows = torch.randperm(n_fit * res, device=device)[:10000]
        s, k = rows // res, rows % res
        p, target = model(u_fit[s], tg[k], paired=True), y_fit[s, k]
        loss = w[0] ** 2 * ((target[:, 0] - p[:, 0]) ** 2).mean() + w[1] ** 2 * ((target[:, 1] - p[:, 1]) ** 2).mean()
        opt.zero_grad()
        w_opt.zero_grad()
        loss.backward()
        opt.step()
        w_opt.step()
        if it % 500 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(u_val, tg, paired=False).cpu().numpy()
            err = relative_error_series(pred, y[n_fit:]).mean()
            if err < best[0]:
                best = (err, copy.deepcopy(model.state_dict()), it)
            if it % 5000 == 0:
                log(f"iteration {it}: train loss {loss.item():.4e}, validation E {err:.4f}, best {best[0]:.4f}")
    return model, best, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--n_train", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss", default="native", choices=["native", "eq5"])
    parser.add_argument("--epochs", type=int, help="FNO epochs (default: the Table S4 value for n_train)")
    parser.add_argument("--config", default=os.path.join(REPO, "configs", "rheometric", "tevp.yaml"))
    parser.add_argument("--out", required=True, help="output checkpoint (.pt)")
    args = parser.parse_args()
    if args.loss == "eq5" and args.variant != "fno_pm":
        parser.error("--loss eq5 is used only with fno_pm")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    data = cfg["data"]
    t = np.linspace(0, data["tmax"], data["resolution"], dtype=np.float32)
    u, y = rheometric.tevp_grf(rheometric.split_keys(data["seed_train"], args.n_train),
                               data["resolution"], data["tmax"], cfg["material"], cfg["grf"])
    n_fit = args.n_train - args.n_train // 10
    set_seed(args.seed)

    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)  # noqa: E731
    if VARIANTS[args.variant]["family"] == "fno":
        epochs = args.epochs or VARIANTS[args.variant]["epochs"][args.n_train]
        model, best, norm = train_fno(args.variant, args.loss, u, y, t, n_fit, epochs, device, log)
    else:
        model, best, norm = train_deeponet(args.variant, u, y, t, n_fit, device, log)
    log(f"{args.variant}: {real_parameters(model):,} real parameters, best validation E {best[0]:.4f} at step {best[2]}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"variant": args.variant, "loss": args.loss, "n_train": args.n_train, "seed": args.seed,
                "state_dict": best[1], "normalization": norm, "t": t,
                "best_step": best[2], "best_validation_error": float(best[0])}, args.out)


if __name__ == "__main__":
    main()
