"""Fig. S6: wake behind a triangular obstacle, per-field E_c vs N_train.

E_c is the relative L2 error over the mesh nodes of each predicted frame, averaged over the 46
predicted frames and over the 24 test simulations (Section III.C); error bars are the standard
deviation over simulations of the frame-averaged error.

Inputs : predictions/flow2d/wake_N{15,25,50,100,200}.npz
Outputs: results/figures/figS6.png/.pdf, results/numbers/figS6.csv
"""

import argparse

import matplotlib.pyplot as plt

import wake_plots as wp

N_TRAIN = [15, 25, 50, 100, 200]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=wp.PREDICTIONS)
    args = parser.parse_args()
    wp.setup_style()

    errors = {}  # N -> [samples, channels]
    for n in N_TRAIN:
        d = wp.load(f"wake_N{n}", args.predictions)
        errors[n] = wp.relative_error_field(d["pred"], d["gt"])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c, (name, color) in enumerate(zip(wp.FIELDS, wp.FIELD_COLORS)):
        _, caps, bars = ax.errorbar(N_TRAIN, [errors[n][:, c].mean() for n in N_TRAIN],
                                    yerr=[errors[n][:, c].std() for n in N_TRAIN], marker="o", color=color,
                                    label=name, capsize=4, capthick=1.2, markeredgecolor="white",
                                    markeredgewidth=0.8, markersize=8, linewidth=1.8, zorder=5)
        for artist in (*bars, *caps):
            artist.set_alpha(0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(N_TRAIN)
    ax.set_xticklabels([str(n) for n in N_TRAIN])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(5.5e-3, ax.get_ylim()[1])
    ax.set_xlabel(r"$N_{\mathrm{train}}$", fontsize=13)
    ax.set_ylabel(r"Relative $L^2$ Error", fontsize=13)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(framealpha=0.9, fontsize=12, loc="upper right")
    fig.tight_layout()
    wp.save(fig, "figS6")
    wp.write_csv("figS6", ["N_train", "field", "E_c_mean", "E_c_std", "n_test"],
                 [[n, wp.FIELD_KEYS[c], e[:, c].mean(), e[:, c].std(), len(e)]
                  for n, e in errors.items() for c in range(5)])


if __name__ == "__main__":
    main()
