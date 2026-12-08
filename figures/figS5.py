"""Fig. S5: Giesekus time series of the first simple-shear test sample for N_train = 100, 1000, 7000.

Inputs : predictions/rheometric/giesekus_N{100,1000,7000}_simple_shear.npz
Outputs: results/figures/figS5.png/.pdf, results/numbers/figS5.csv (E_c of the plotted sample)
"""

import argparse

import matplotlib.pyplot as plt

import rheometric_plots as rp

RUNS = [(100, rp.BLUE), (1000, rp.GREEN), (7000, rp.VERMILION)]
SAMPLE = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=rp.PREDICTIONS)
    args = parser.parse_args()
    rp.setup_style()

    runs = [(n, color, rp.load(f"giesekus_N{n}_simple_shear", args.predictions)) for n, color in RUNS]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    rp.timeseries_by_ntrain(axes, runs, rp.GIESEKUS_CHANNELS, SAMPLE)
    fig.tight_layout()
    rp.save(fig, "figS5")
    rp.write_csv("figS5", ["N_train", "sample", "E_sigma11", "E_sigma22", "E_sigma12"],
                 [[n, SAMPLE, *rp.channel_errors(d)[SAMPLE]] for n, _, d in runs])


if __name__ == "__main__":
    main()
