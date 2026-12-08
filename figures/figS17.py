"""Fig. S17 and the numbers of SI Section F / main text Section IV: one Giesekus model across alpha.

Inputs   predictions/multialpha/giesekus_{5levels,3levels,noalpha}.npz  (experiments/multialpha/evaluate.py)
Outputs  results/figures/figS17.png, .pdf
         results/numbers/figS17_panel_{a,b,c}.csv   plotted values
         results/numbers/figS17.json                the values quoted in the text, with the published values

Error: per-channel relative L2 error E_c in physical units (rheoformer.metrics.relative_error_series),
averaged over sigma_11, sigma_22, sigma_12 per sample; then mean and standard deviation (ddof = 1)
over the 200 GRF test samples at each alpha (pooled over the alphas of a group for the quoted values).
N1 = sigma_22 - sigma_11: in simple shear du12 != 0 the flow is along x2 and the gradient along x1.

    python figures/figS17.py
"""

import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
from rheoformer.metrics import relative_error_series  # noqa: E402

TRAIN = {"giesekus_5levels": [0.1, 0.2, 0.3, 0.4, 0.5], "giesekus_3levels": [0.1, 0.3, 0.5],
         "giesekus_noalpha": [0.1, 0.2, 0.3, 0.4, 0.5]}
ALPHA_SHOW = [0.1, 0.25, 0.45, 0.7]   # panels (b), (c): one training, two held-out, one outside value
PAIRED_INPUT = 23                     # panel (b): the median-error input (of 50) at alpha = 0.1, 0.25 and 0.45
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9", "#E69F00"]
C_MODEL = {"giesekus_5levels": COLORS[0], "giesekus_3levels": COLORS[1]}
C_ALPHA = dict(zip(ALPHA_SHOW, [COLORS[2], COLORS[3], COLORS[5], COLORS[6]]))
MARKER = {"training": ("o", True), "held-out": ("s", False), "out of range": ("^", False)}
PUBLISHED = {  # value quoted in the text, tolerance (0.005 for values given to two decimals)
    "5levels_training_values": (0.047, 0.002), "5levels_held_out_in_range": (0.044, 0.002),
    "3levels_held_out_in_range": (0.047, 0.002), "5levels_alpha_0.05": (0.095, 0.002),
    "5levels_alpha_0.8": (0.095, 0.002), "noalpha_in_range": (0.18, 0.005)}


def regime(a, model):
    if any(np.isclose(a, TRAIN[model])):
        return "training"
    return "held-out" if 0.1 < a < 0.5 else "out of range"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=os.path.join(REPO, "predictions/multialpha"))
    parser.add_argument("--results", default=os.path.join(REPO, "results"))
    args = parser.parse_args()
    P = {m: np.load(os.path.join(args.predictions, f"{m}.npz")) for m in TRAIN}
    alphas = P["giesekus_5levels"]["alpha"]
    # per-sample channel-averaged error [alpha, sample]
    E = {m: np.stack([relative_error_series(p, y).mean(-1) for p, y in zip(d["grf_pred"], d["grf_exact"])])
         for m, d in P.items()}

    # ---- numbers -----------------------------------------------------------------------------------------------
    def pooled(m, sel):
        e = E[m][[i for i, a in enumerate(alphas) if sel(a)]].ravel()
        return {"mean": float(e.mean()), "std": float(e.std(ddof=1)), "n_samples": int(e.size)}

    inside = lambda a: 0.1 - 1e-9 < a < 0.5 + 1e-9  # noqa: E731
    num = {"5levels_training_values": pooled("giesekus_5levels", lambda a: regime(a, "giesekus_5levels") == "training"),
           "5levels_held_out_in_range": pooled("giesekus_5levels", lambda a: regime(a, "giesekus_5levels") == "held-out"),
           "3levels_held_out_in_range": pooled("giesekus_3levels", lambda a: regime(a, "giesekus_3levels") == "held-out"),
           "5levels_alpha_0.05": pooled("giesekus_5levels", lambda a: np.isclose(a, 0.05)),
           "5levels_alpha_0.8": pooled("giesekus_5levels", lambda a: np.isclose(a, 0.8)),
           "noalpha_in_range": pooled("giesekus_noalpha", inside)}
    for k, (pub, tol) in PUBLISHED.items():
        num[k].update(published=pub, tolerance=tol, deviation=num[k]["mean"] - pub, ok=abs(num[k]["mean"] - pub) <= tol)

    # ---- panel data --------------------------------------------------------------------------------------------
    rows_a = [[m, a, regime(a, m), E[m][i].mean(), E[m][i].std(ddof=1), E[m].shape[1]]
              for m in TRAIN for i, a in enumerate(alphas)]
    d5 = P["giesekus_5levels"]
    t = d5["time"]
    rows_b, rows_c = [], []
    for a in ALPHA_SHOW:
        i = int(np.argmin(np.abs(alphas - a)))
        p, y = d5["paired_pred"][i, PAIRED_INPUT], d5["paired_exact"][i, PAIRED_INPUT]
        rows_b += [[a, t[k], p[k, 2], y[k, 2], p[k, 1] - p[k, 0], y[k, 1] - y[k, 0]] for k in range(len(t))]
        for j, wi in enumerate(d5["Wi"]):
            p, y = d5["shear_pred"][i, j, -1], d5["shear_exact"][i, j, -1]     # t = 5 s
            rows_c.append([a, wi, p[2], y[2], p[1] - p[0], y[1] - y[0]])
    cols = ["alpha", "s12_pred", "s12_exact", "N1_pred", "N1_exact"]
    pb = {c: np.array([r[k] for r in rows_b]) for k, c in enumerate(cols[:1] + ["t"] + cols[1:])}
    pc = {c: np.array([r[k] for r in rows_c]) for k, c in enumerate(cols[:1] + ["Wi"] + cols[1:])}
    hi = np.isclose(pc["Wi"], 0.9)
    under = np.round(1 - pc["N1_pred"][hi] / pc["N1_exact"][hi], 6)
    num["N1_underprediction_t5_Wi0.9"] = {"by_alpha": dict(zip([f"{a:g}" for a in pc["alpha"][hi]], under.tolist())),
                                         "published": "6 to 17 %",
                                         "ok": bool(round(100 * under.min()) == 6 and round(100 * under.max()) == 17)}
    os.makedirs(os.path.join(args.results, "numbers"), exist_ok=True)
    os.makedirs(os.path.join(args.results, "figures"), exist_ok=True)
    for k, header, rows in (("a", ["model", "alpha", "regime", "mean_error", "std_error", "n_samples"], rows_a),
                            ("b", list(pb), rows_b), ("c", list(pc), rows_c)):
        with open(os.path.join(args.results, "numbers", f"figS17_panel_{k}.csv"), "w", newline="") as f:
            csv.writer(f).writerows([header] + [[f"{v:.8g}" if isinstance(v, float) else v for v in r] for r in rows])
    with open(os.path.join(args.results, "numbers", "figS17.json"), "w") as f:
        json.dump(num, f, indent=1)
    for k, v in num.items():
        print(k, {q: (round(w, 4) if isinstance(w, float) else w) for q, w in v.items()})

    # ---- figure ------------------------------------------------------------------------------------------------
    # Times New Roman as in the paper if installed, else the Times-like STIX font shipped with matplotlib
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "cm", "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in"})
    fig = plt.figure(figsize=(7.0, 3.0))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.2, 1.1, 1.1], wspace=0.26, left=0.07, right=0.99, bottom=0.14,
                  top=0.93)
    axa = fig.add_subplot(gs[0])
    gb, gc = (GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[k], hspace=0.08) for k in (1, 2))
    axb1 = fig.add_subplot(gb[0])
    axb2 = fig.add_subplot(gb[1], sharex=axb1)
    axc1 = fig.add_subplot(gc[0])
    axc2 = fig.add_subplot(gc[1], sharex=axc1)

    # (a) error versus alpha; the two multi-alpha models are offset by -+0.004 so that error bars do not overlap
    axa.axvspan(0.1, 0.5, color="0.9", zorder=0, lw=0)
    for m, off in (("giesekus_5levels", -0.004), ("giesekus_3levels", 0.004)):
        x, mean = alphas + off, E[m].mean(1)
        axa.errorbar(x, mean, yerr=E[m].std(1, ddof=1), color=C_MODEL[m], lw=0.8, elinewidth=0.6, capsize=1.5, zorder=2)
        for reg, (mk, filled) in MARKER.items():
            q = np.array([regime(a, m) == reg for a in alphas])
            axa.plot(x[q], mean[q], ls="none", marker=mk, ms=3.6, mew=0.9, color=C_MODEL[m],
                     mfc=C_MODEL[m] if filled else "white", zorder=3)
    axa.plot(alphas, E["giesekus_noalpha"].mean(1), ls=":", color="0.45", lw=1.0, marker="x", ms=3.0, mew=0.8,
             zorder=1.5)
    axa.set_yscale("log")
    axa.set_xlim(0, 0.85)
    axa.set_ylim(0.02, 1.5)
    yt = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    axa.yaxis.set_major_locator(ticker.FixedLocator(yt))
    axa.yaxis.set_major_formatter(ticker.FixedFormatter([f"{v:g}" for v in yt]))
    axa.yaxis.set_minor_formatter(ticker.NullFormatter())
    axa.set_xlabel(r"$\alpha$")
    axa.set_ylabel(r"relative $L^2$ error")

    # (b) one held-out GRF input at four alphas
    for a in ALPHA_SHOW:
        q = np.isclose(pb["alpha"], a)
        for ax, c in ((axb1, "s12"), (axb2, "N1")):
            ax.plot(pb["t"][q], pb[f"{c}_pred"][q], "-", color=C_ALPHA[a], lw=1.2)
            ax.plot(pb["t"][q], pb[f"{c}_exact"][q], "--", color="k", lw=0.8, zorder=3)
    axb1.set_xlim(0, 5)
    axb1.set_ylabel(r"$\sigma_{12}$ [Pa]", fontsize=8)
    axb2.set_ylabel(r"$N_1$ [Pa]", fontsize=8)
    axb2.set_xlabel(r"$t$ [s]")

    # (c) start-up simple shear, values at t = 5 s, log-log. The predicted N1 at alpha = 0.7, Wi = 0.1 is negative
    # (-0.0007 Pa; exact 0.019 Pa) and is not drawn.
    for a in ALPHA_SHOW:
        q = np.isclose(pc["alpha"], a)
        for ax, c in ((axc1, "s12"), (axc2, "N1")):
            ax.plot(pc["Wi"][q], pc[f"{c}_pred"][q], "-", marker="x", ms=3.5, mew=0.9, color=C_ALPHA[a], lw=1.2)
            ax.plot(pc["Wi"][q], pc[f"{c}_exact"][q], "--", marker="o", ms=3.2, mfc="white", mew=0.8, color=C_ALPHA[a],
                    lw=0.96)
    axc1.set_ylabel(r"$\sigma_{12}$ [Pa]", fontsize=8)
    axc2.set_ylabel(r"$N_1$ [Pa]", fontsize=8)
    axc2.set_xlabel(r"$\mathrm{Wi}$")
    axc2.set_xscale("log")
    axc2.set_xlim(0.08, 1.1)
    axc2.xaxis.set_major_locator(ticker.FixedLocator(d5["Wi"]))
    axc2.xaxis.set_major_formatter(ticker.FixedFormatter([f"{w:g}" for w in d5["Wi"]]))
    axc2.xaxis.set_minor_locator(ticker.NullLocator())

    for ax in (axb1, axb2, axc1, axc2):
        ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
    for ax, yt, lim in ((axc1, [0.1, 0.2, 0.5], (0.06, 1.2)), (axc2, [0.02, 0.05, 0.1, 0.2, 0.5, 1.0], (0.012, 2.0))):
        ax.set_yscale("log", nonpositive="mask")
        ax.yaxis.set_major_locator(ticker.FixedLocator(yt))
        ax.yaxis.set_major_formatter(ticker.FixedFormatter([f"{v:g}" for v in yt]))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_ylim(*lim)
    for ax in (axb1, axc1):
        plt.setp(ax.get_xticklabels(), visible=False)
    for ax in (axa, axb1, axb2, axc1, axc2):
        ax.tick_params(which="both", top=True, right=True)

    leg = dict(frameon=False, fontsize=8.5, borderaxespad=0.3, labelspacing=0.25, handletextpad=0.4)
    h_model = [Line2D([], [], color=C_MODEL["giesekus_5levels"], marker="o", ms=3.6, lw=0.8, label=r"5 $\alpha$ inputs"),
               Line2D([], [], color=C_MODEL["giesekus_3levels"], marker="o", ms=3.6, lw=0.8, label=r"3 $\alpha$ inputs"),
               Line2D([], [], color="0.45", ls=":", lw=1.0, marker="x", ms=3.0, mew=0.8, label=r"no $\alpha$ input")]
    h_marker = [Line2D([], [], color="0.3", marker=mk, mfc="0.3" if filled else "white", ls="none", ms=3.6, label=reg)
                for reg, (mk, filled) in MARKER.items()]
    axa.add_artist(axa.legend(handles=h_model, loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.4, **leg))
    axa.legend(handles=h_marker, loc="upper right", bbox_to_anchor=(0.50, 1.0), handlelength=1.0, **leg)
    axb1.legend(handles=[Line2D([], [], color=C_ALPHA[a], lw=1.2, label=rf"$\alpha={a:g}$") for a in ALPHA_SHOW],
                loc="lower right", handlelength=0.8,
                **{**leg, "fontsize": 8, "labelspacing": 0.12, "borderaxespad": 0.75, "handletextpad": 0.3})
    axc1.legend(handles=[Line2D([], [], color="0.3", lw=1.2, label="predicted"),
                         Line2D([], [], color="k", ls="--", lw=0.8, label="exact")],
                loc="upper left", handlelength=1.8, **leg)
    for ax, lab in ((axa, "(a)"), (axb1, "(b)"), (axc1, "(c)")):
        ax.text(-0.20 if ax is axa else -0.22, 1.02, lab, transform=ax.transAxes, fontsize=10, fontweight="bold",
                va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.results, "figures", f"figS17.{ext}"), dpi=600, bbox_inches="tight")


if __name__ == "__main__":
    main()
