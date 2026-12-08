"""Fig. S10: Giesekus per-channel error vs GRF output scale S (model N_train = 7000, trained at S = 1).

Mean +- one standard deviation over 20 GRF test samples of the per-channel E_c. S scales the
GRF variance, so input amplitudes scale as sqrt(S).

Inputs : predictions/rheometric/giesekus_N7000_grf_S{0.5,...,6.0}.npz
Outputs: results/figures/figS10.png/.pdf, results/numbers/figS10.csv
"""

import argparse

import matplotlib.pyplot as plt

import rheometric_plots as rp

SCALES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=rp.PREDICTIONS)
    args = parser.parse_args()
    rp.setup_style()

    errors = {s: rp.channel_errors(rp.load(f"giesekus_N7000_grf_S{s}", args.predictions)) for s in SCALES}
    fig, ax = plt.subplots(figsize=(7, 5))
    rp.per_channel_vs_scale(ax, errors, rp.GIESEKUS_CHANNELS)
    fig.tight_layout()
    rp.save(fig, "figS10")
    rp.write_csv("figS10", ["S", "channel", "mean", "std", "n_samples"],
                 [[s, c, e[:, c].mean(), e[:, c].std(), len(e)] for s, e in errors.items() for c in range(e.shape[1])])


if __name__ == "__main__":
    main()
