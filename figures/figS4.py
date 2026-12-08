"""Fig. S4: Giesekus per-channel error vs training set size, startup of simple shear.

Bars: per-channel E_c (series norm, physical units) of sigma_11, sigma_22, sigma_12,
averaged over the 20 test samples.

Inputs : predictions/rheometric/giesekus_N{100,250,500,1000,3000,7000}_simple_shear.npz
Outputs: results/figures/figS4.png/.pdf, results/numbers/figS4.csv
"""

import argparse

import matplotlib.pyplot as plt

import rheometric_plots as rp

N_TRAIN = [100, 250, 500, 1000, 3000, 7000]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=rp.PREDICTIONS)
    args = parser.parse_args()
    rp.setup_style()

    errors = {n: rp.channel_errors(rp.load(f"giesekus_N{n}_simple_shear", args.predictions)) for n in N_TRAIN}
    fig, ax = plt.subplots(figsize=(7.2, 5))
    rp.per_channel_bars(ax, errors, rp.GIESEKUS_CHANNELS)   # automatic y-range, as in the published figure
    fig.tight_layout()
    rp.save(fig, "figS4")
    rp.write_csv("figS4", ["protocol", "N_train", "channel", "mean", "std", "n_samples"],
                 rp.per_channel_rows(errors, "simple_shear"))


if __name__ == "__main__":
    main()
