"""Fig. S9: TEVP time series at GRF output scales S = 1, 3, 6, 10 (model N_train = 1000).

Top row lambda(t), bottom row sigma_12(t). The plotted test sample is the one of the published
figure: sample 3 at S = 1 and sample 10 at S > 1 (same seed, so the same GRF shape at every S > 1).

Inputs : predictions/rheometric/tevp_N1000_grf_S{1.0,3.0,6.0,10.0}.npz
Outputs: results/figures/figS9.png/.pdf, results/numbers/figS9.csv (E_c of the plotted samples)
"""

import argparse

import matplotlib.pyplot as plt

import rheometric_plots as rp

PANELS = [(1.0, 3), (3.0, 10), (6.0, 10), (10.0, 10)]   # (S, test sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=rp.PREDICTIONS)
    args = parser.parse_args()
    rp.setup_style()

    runs = [(s, i, rp.load(f"tevp_N1000_grf_S{s}", args.predictions)) for s, i in PANELS]
    fig, axes = plt.subplots(2, len(runs), figsize=(16, 6.4))
    rp.timeseries_by_scale(axes, runs, rp.TEVP_CHANNELS)
    fig.tight_layout()
    rp.save(fig, "figS9")
    rp.write_csv("figS9", ["S", "sample", "E_lambda", "E_sigma12"],
                 [[s, i, *rp.channel_errors(d)[i]] for s, i, d in runs])


if __name__ == "__main__":
    main()
