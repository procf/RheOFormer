"""Fig. S16: ratio of the RheOFormer error to the interpolation-baseline error per field, wake, N_train = 25.

For each of the seven N = 25 models the ratio is (mean RheOFormer error) / (mean baseline error) over the 18
held-out cases with vortex shedding (Wi >= 0.4). Bars: mean over the models; error bars: standard deviation
(ddof = 0); dots: individual models.
(a) full-field error (Eq. 5 over t = 1-10 s) and error over the last quarter of the window (t = 7.8-10 s)
(b) error of the shedding frequency and of the fluctuation amplitude

Inputs   results/numbers/interp_wake_N25_metrics.csv   (experiments/interpolation_baseline/evaluate_wake.py)
Outputs  results/figures/figS16.png, .pdf; results/numbers/figS16.csv (ratio per model, field and measure)

    python figures/figS16.py
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import ticker  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUMBERS = os.path.join(REPO, "results", "numbers")
CHANNELS = ("u_x", "u_y", "s_xx", "s_yy", "s_xy")
FIELDS = [r"$u_x$", r"$u_y$", r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\sigma_{xy}$"]
STEADY = 0.4
PANELS = [(("full", "Full-field error", "#b2182b"), ("last25", "Last quarter of window", "#2f5d8a")),
          (("freq_err_Hz", "Shedding frequency", "#7a5aa6"), ("amp", "Fluctuation amplitude", "#ef8a3b"))]


def model_ratios(path):
    """{(metric, channel): {model: mean RheOFormer error / mean baseline error over the cases with Wi >= 0.4}}."""
    acc = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if float(r["Wi"]) >= STEADY:
                acc[(r["metric"], r["channel"], r["model"], r["method"])].append(float(r["value"]))
    out = defaultdict(dict)
    for (metric, ch, model, method), v in acc.items():
        if method == "RheOFormer":
            out[(metric, ch)][model] = np.mean(v) / np.mean(acc[(metric, ch, model, "interpolation")])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metrics", default=os.path.join(NUMBERS, "interp_wake_N25_metrics.csv"))
    p.add_argument("--out", default=os.path.join(REPO, "results", "figures", "figS16"))
    args = p.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "cm", "font.size": 17, "axes.labelsize": 19,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 15})
    R = model_ratios(args.metrics)
    fig, ax = plt.subplots(1, 2, figsize=(20, 6.8), sharey=True)
    rows, w = [], 0.38
    for k, (a, panel) in enumerate(zip(ax, PANELS)):
        for j, (metric, name, color) in enumerate(panel):
            for c, ch in enumerate(CHANNELS):
                r = np.array(list(R[(metric, ch)].values()))
                x = c + (j - 0.5) * w
                a.bar(x, r.mean(), w, yerr=r.std(), capsize=4, color=color, alpha=0.85, label=name if c == 0 else None)
                a.plot(np.full(len(r), x), r, "k.", ms=5)
                rows += [dict(metric=metric, channel=ch, model=m, ratio=f"{v:.6f}") for m, v in R[(metric, ch)].items()]
        a.axhline(1, color="k", lw=1)
        a.set_yscale("log")
        a.set_xticks(range(5))
        a.set_xticklabels(FIELDS)
        a.legend(frameon=False, loc="upper left")
        a.grid(alpha=0.3, ls="--", axis="y")
        a.text(-0.08 if k == 0 else -0.03, 1.02, f"({'ab'[k]})", transform=a.transAxes, fontsize=20, fontweight="bold")
    ax[0].yaxis.set_major_locator(ticker.FixedLocator([0.1, 0.2, 0.5, 1, 2]))
    ax[0].yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax[0].yaxis.set_minor_formatter(ticker.NullFormatter())
    ax[0].set_ylabel("Error ratio RheOFormer / baseline")
    ax[0].set_ylim(0.08, 2.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=250, bbox_inches="tight")
    with open(os.path.join(NUMBERS, "figS16.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
