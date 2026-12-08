"""Fig. S13: effect of the training loss, Oldroyd-B 4:1 contraction, N_train = 64 (SI Section B).

(a) Test relative L2 error per field (one norm over the 16 predicted frames and the nodes, denormalized
    fields; experiments/loss_ablation/evaluate.py), averaged over the 16 test simulations; bars = mean
    over the three seeds, error bars = +-1 std over seeds (ddof = 1).
(b) Test relative L2 error during training, averaged over the five fields; mean +- std over seeds. The
    error was evaluated (model in eval mode, same metric as (a)) before training, after the first epoch
    and then every 10 epochs (160 iterations; one epoch = 64 simulations / batch 4 = 16 iterations).
(c) Test relative L2 error of each test simulation vs Wi (= 40 u_in), mean +- std over seeds.
Also writes the training-loss decrease quoted in the SI text (pointwise loss "about 2000", Eq. (5)
"about 170"): the training loss averaged over the first epoch divided by its average over the last
epoch (each loss in its own units; first epoch inside the curriculum, 4 output frames).

Inputs : results/numbers/loss_ablation_per_sample.csv     (experiments/loss_ablation/evaluate.py)
         results/numbers/loss_ablation_history/<loss>_s<seed>.csv
             iteration, train_loss (mean over the epoch ending there), test_relL2_<field>.
             The committed files were extracted from the per-epoch logs of the original training runs
             (only the rows where the test error was evaluated). A retrained run writes the same
             columns in <out>/history.csv (scripts/train_flow2d.py with configs/flow2d/loss_ablation/);
             point --history at a folder of such files renamed <loss>_s<seed>.csv.
Outputs: results/figures/figS13.png, .pdf
         results/numbers/figS13_panel_{a,b,c}.csv, results/numbers/figS13.json

    python figures/figS13.py
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUMBERS = os.path.join(REPO, "results", "numbers")
LOSSES = ["pointwise_relative", "mse", "relative_l2", "joint_relative"]
NAME = {"pointwise_relative": "Pointwise relative", "mse": "MSE",
        "relative_l2": "Global per-channel relative (this work)", "joint_relative": "Global joint relative"}
COLORS = {"pointwise_relative": "#d62728", "mse": "#ff7f0e", "relative_l2": "#1f77b4", "joint_relative": "#2ca02c"}
SEEDS = [0, 1, 2]
CHANNELS = ["u_x", "u_y", "s_xx", "s_yy", "s_xy"]
CH_TEX = dict(zip(CHANNELS, [r"$u_x$", r"$u_y$", r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\sigma_{xy}$"]))
BAR_YMAX = 0.65                                  # fixed top of panel (a) unless a bar would be clipped
FLOOR = 1e-6                                     # lower clip of the shaded bands on log axes


def tag(ax, t):
    ax.text(-0.02, 1.02, f"({t})", transform=ax.transAxes, ha="right", va="bottom", fontsize=15)


def panel_a(ax, seed_means):
    """seed_means: per (loss, seed, channel) mean over the test simulations."""
    w, xs, top, rows = 0.2, np.arange(len(CHANNELS)), 0, []
    for i, loss in enumerate(LOSSES):
        g = seed_means.loc[loss].groupby("channel")
        mu, sd = g.mean().reindex(CHANNELS), g.std(ddof=1).reindex(CHANNELS)
        top = max(top, (mu + sd).max())
        ax.bar(xs + (i - 1.5) * w, mu, w, yerr=sd, capsize=3, color=COLORS[loss], label=NAME[loss], error_kw={"lw": 1})
        rows += [dict(loss=loss, channel=c, mean=mu[c], std=sd[c]) for c in CHANNELS]
    ax.set_xticks(xs)
    ax.set_xticklabels([CH_TEX[c] for c in CHANNELS], fontsize=15)
    ax.set_yscale("log")
    ax.set_ylim(ax.get_ylim()[0], max(BAR_YMAX, top * 1.15))
    ax.set_ylabel("Test relative $L_2$ error")
    ax.grid(alpha=0.3, axis="y", which="both", lw=0.5)
    ax.legend(loc="upper left", frameon=False, fontsize=14, handlelength=1.4, labelspacing=0.3)
    return pd.DataFrame(rows)


def panel_b(ax, history):
    rows = []
    for loss in LOSSES:
        v = pd.concat([history[(loss, s)].set_index("iteration")[[f"test_relL2_{c}" for c in CHANNELS]].mean(axis=1)
                       for s in SEEDS], axis=1).dropna()   # iterations logged for every seed
        mu, sd = v.mean(axis=1), v.std(axis=1, ddof=1)
        ax.plot(v.index, mu, color=COLORS[loss], lw=1.5, label=NAME[loss])
        ax.fill_between(v.index, np.clip(mu - sd, FLOOR, None), mu + sd, color=COLORS[loss], alpha=0.2, lw=0)
        rows.append(pd.DataFrame(dict(loss=loss, iteration=v.index, mean=mu.values, std=sd.values)))
    ax.set_yscale("log")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Relative $L_2$ error (mean over fields)")
    ax.ticklabel_format(axis="x", style="plain")
    ax.grid(alpha=0.3, which="both", lw=0.5)
    return pd.concat(rows)


def panel_c(ax, per_sample, ch, ylabel):
    hi, lo, rows = 0, np.inf, []
    for loss in LOSSES:
        g = per_sample[(per_sample.loss == loss) & (per_sample.channel == ch)].groupby("Wi")["rel_l2"]
        mu, sd = g.mean(), g.std(ddof=1)
        hi, lo = max(hi, (mu + sd).max()), min(lo, (mu - sd).clip(lower=FLOOR).min())
        ax.plot(mu.index, mu.values, "o-", ms=3.5, lw=1.3, color=COLORS[loss], label=NAME[loss])
        ax.fill_between(mu.index, np.clip(mu - sd, FLOOR, None), mu + sd, color=COLORS[loss], alpha=0.2, lw=0)
        rows.append(pd.DataFrame(dict(loss=loss, channel=ch, Wi=mu.index, mean=mu.values, std=sd.values)))
    ax.set_yscale("log")
    ax.set_ylim(lo / 1.5, hi * 1.7)               # headroom for the field label
    ax.text(0.05, 0.95, CH_TEX[ch], transform=ax.transAxes, ha="left", va="top", fontsize=20)
    ax.set_xlabel("Wi")
    if ylabel:
        ax.set_ylabel("Test relative $L_2$ error")
    ax.grid(alpha=0.3, which="both", lw=0.5)
    return pd.concat(rows)


def loss_decrease(history):
    """First-epoch over last-epoch mean training loss, per seed, and its mean over seeds."""
    out = {}
    for loss in LOSSES:
        f = []
        for s in SEEDS:
            h = history[(loss, s)].dropna(subset=["train_loss"]).sort_values("iteration")
            f.append(h.train_loss.iloc[0] / h.train_loss.iloc[-1])
        out[loss] = dict(per_seed=[round(x, 1) for x in f], mean=round(float(np.mean(f)), 1))
    out["published"] = {"pointwise_relative": "about 2000", "relative_l2": "about 170"}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per_sample", default=os.path.join(NUMBERS, "loss_ablation_per_sample.csv"))
    parser.add_argument("--history", default=os.path.join(NUMBERS, "loss_ablation_history"))
    parser.add_argument("--results", default=os.path.join(REPO, "results"))
    args = parser.parse_args()

    per_sample = pd.read_csv(args.per_sample)
    seed_means = per_sample.groupby(["loss", "seed", "channel"])["rel_l2"].mean()
    history = {(loss, s): pd.read_csv(os.path.join(args.history, f"{loss}_s{s}.csv")) for loss in LOSSES for s in SEEDS}

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.labelsize": 14, "xtick.labelsize": 12,
                         "ytick.labelsize": 12, "legend.fontsize": 12, "axes.linewidth": 1.2})
    fig = plt.figure(figsize=(18, 9.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.17)
    g1 = gs[0].subgridspec(1, 2, width_ratios=[1.15, 1], wspace=0.18)
    g2 = gs[1].subgridspec(1, 5, wspace=0.28)
    axa, axb = fig.add_subplot(g1[0]), fig.add_subplot(g1[1])
    pa = panel_a(axa, seed_means)
    tag(axa, "a")
    pb = panel_b(axb, history)
    tag(axb, "b")
    pc = []
    for i, ch in enumerate(CHANNELS):
        ax = fig.add_subplot(g2[i])
        pc.append(panel_c(ax, per_sample, ch, ylabel=(i == 0)))
        if i == 0:
            tag(ax, "c")

    os.makedirs(os.path.join(args.results, "figures"), exist_ok=True)
    os.makedirs(os.path.join(args.results, "numbers"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.results, "figures", f"figS13.{ext}"), dpi=300, bbox_inches="tight")
    for df, k in ((pa, "a"), (pb, "b"), (pd.concat(pc), "c")):
        df.to_csv(os.path.join(args.results, "numbers", f"figS13_panel_{k}.csv"), index=False, float_format="%.6g")
    decrease = loss_decrease(history)
    with open(os.path.join(args.results, "numbers", "figS13.json"), "w") as f:
        json.dump({"training_loss_first_over_last_epoch": decrease}, f, indent=1)
    print("training loss, first / last epoch:", decrease)


if __name__ == "__main__":
    main()
