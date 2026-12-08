"""Fig. S3: TEVP time series of the first test sample for N_train = 50, 500, 1000.

(a, b) startup of steady shear: lambda(t), sigma_12(t); (c, d) oscillatory shear.

Inputs : predictions/rheometric/tevp_N{50,500,1000}_{startup_shear,oscillatory}.npz
Outputs: results/figures/figS3.png/.pdf, results/numbers/figS3.csv (E_c of the plotted sample)
"""

import argparse

import matplotlib.pyplot as plt

import rheometric_plots as rp

RUNS = [(50, rp.BLUE), (500, rp.GREEN), (1000, rp.VERMILION)]
SAMPLE = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=rp.PREDICTIONS)
    args = parser.parse_args()
    rp.setup_style()

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    rows = []
    for row, protocol in enumerate(("startup_shear", "oscillatory")):
        runs = [(n, color, rp.load(f"tevp_N{n}_{protocol}", args.predictions)) for n, color in RUNS]
        rp.timeseries_by_ntrain(axes[row], runs, rp.TEVP_CHANNELS, SAMPLE)
        rows += [[protocol, n, SAMPLE, *rp.channel_errors(d)[SAMPLE]] for n, _, d in runs]
    for ax, label in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)")):
        rp.panel_label(ax, label, x=-0.15, y=0.98)
    fig.tight_layout()
    rp.save(fig, "figS3")
    rp.write_csv("figS3", ["protocol", "N_train", "sample", "E_lambda", "E_sigma12"], rows)


if __name__ == "__main__":
    main()
