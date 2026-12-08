"""Fig. S2: TEVP per-channel error vs training set size.

(a) startup of steady shear, (b) oscillatory shear A cos(w t) with random A, w.
Bars: per-channel E_c (series norm, physical units) averaged over the 20 test samples.

Inputs : predictions/rheometric/tevp_N{50,100,250,500,1000,7000}_{startup_shear,oscillatory}.npz
Outputs: results/figures/figS2.png/.pdf, results/numbers/figS2.csv
"""

import argparse

import matplotlib.pyplot as plt

import rheometric_plots as rp

N_TRAIN = [50, 100, 250, 500, 1000, 7000]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=rp.PREDICTIONS)
    args = parser.parse_args()
    rp.setup_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    rows = []
    for ax, protocol, label in zip(axes, ("startup_shear", "oscillatory"), ("(a)", "(b)")):
        errors = {n: rp.channel_errors(rp.load(f"tevp_N{n}_{protocol}", args.predictions)) for n in N_TRAIN}
        rp.per_channel_bars(ax, errors, rp.TEVP_CHANNELS)
        ax.set_ylim(0.007, 0.42)        # y-range of the published figure
        rp.panel_label(ax, label)
        rows += rp.per_channel_rows(errors, protocol)
    fig.tight_layout()
    rp.save(fig, "figS2")
    rp.write_csv("figS2", ["protocol", "N_train", "channel", "mean", "std", "n_samples"], rows)


if __name__ == "__main__":
    main()
