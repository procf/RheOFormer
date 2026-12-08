"""Fig. S15: wake comparison over the seven models trained on 25 simulations, vs the held-out Wi.

Rows u_y (a-d) and u_x (e-h); columns: full-field error (Eq. 5 over t = 1-10 s), fluctuation-amplitude error,
fluctuation-energy ratio (1 = exact) and shedding-frequency error [Hz]. Lines: mean over the seven models
(wake_N25, wake_N25_ctrl, wake_N25_anchored_s0..s4) at each of the 24 held-out test cases; bands: mean +- standard
deviation over the models (ddof = 0; on the log axes the lower edge is clipped at a quarter of the mean so the band
stays drawable), as in the original figure. Grey: steady wake (Wi < 0.4, no shedding).

Inputs   results/numbers/interp_wake_N25_metrics.csv   (experiments/interpolation_baseline/evaluate_wake.py)
Outputs  results/figures/figS15.png, .pdf; results/numbers/figS15.csv (plotted mean and std)

    python figures/figS15.py
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUMBERS = os.path.join(REPO, "results", "numbers")
COLOR = {"RheOFormer": "#1f5fa8", "interpolation": "#c62828"}
STYLE = {"RheOFormer": "-o", "interpolation": "--s"}
LABEL = {"RheOFormer": "RheOFormer", "interpolation": "Baseline"}
STEADY = 0.4       # below this Wi the wake does not shed
COLUMNS = [("full", "Full-field error", True), ("amp", "Fluctuation amplitude error", True),
           ("amp_ratio", "Fluctuation energy ratio", False), ("freq_err_Hz", "Shedding-frequency error (Hz)", False)]
ROWS = [("u_y", "$u_y$"), ("u_x", "$u_x$")]


def load_metrics(path):
    """{(method, metric, channel): {Wi: [value per model]}}."""
    d = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            d[(r["method"], r["metric"], r["channel"])][float(r["Wi"])].append(float(r["value"]))
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metrics", default=os.path.join(NUMBERS, "interp_wake_N25_metrics.csv"))
    p.add_argument("--out", default=os.path.join(REPO, "results", "figures", "figS15"))
    args = p.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "cm", "font.size": 17, "axes.labelsize": 19,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 15})
    D = load_metrics(args.metrics)
    fig, ax = plt.subplots(2, 4, figsize=(25, 11))
    out = []
    for i, (ch, name) in enumerate(ROWS):
        for j, (metric, label, log) in enumerate(COLUMNS):
            a = ax[i, j]
            for method in ("RheOFormer", "interpolation"):
                per_wi = D[(method, metric, ch)]
                wi = np.array(sorted(per_wi))
                v = np.array([per_wi[w] for w in wi])                     # [cases, 7 models]
                mu, sd = v.mean(1), v.std(1)
                lo = np.maximum(mu - sd, 0.25 * mu) if log else mu - sd
                a.fill_between(wi, lo, mu + sd, color=COLOR[method], alpha=0.2, lw=0)
                a.plot(wi, mu, STYLE[method], color=COLOR[method], ms=6, lw=2, label=LABEL[method])
                out += [dict(channel=ch, metric=metric, method=method, Wi=f"{w:.5f}", n_models=v.shape[1],
                             mean=f"{m:.6e}", std=f"{s:.6e}") for w, m, s in zip(wi, mu, sd)]
            if metric == "amp_ratio":
                a.axhline(1, color="k", lw=1)
            a.axvspan(0.09, STEADY, color="#bbbbbb", alpha=0.2, lw=0)
            a.grid(alpha=0.3, ls="--")
            if log:
                a.set_yscale("log")
            a.set_ylabel(f"{label}, {name}")
            a.set_xlabel("Wi")
            a.text(-0.17, 1.02, f"({'abcdefgh'[4 * i + j]})", transform=a.transAxes, fontsize=20, fontweight="bold")
    ax[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=250, bbox_inches="tight")
    with open(os.path.join(NUMBERS, "figS15.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
