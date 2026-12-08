"""Table S2: effect of the training loss on the accuracy, Oldroyd-B 4:1 contraction, N_train = 64 (SI Section B).

Per loss and channel: test relative L2 error (one norm over the predicted frames and nodes,
denormalized fields; see experiments/loss_ablation/evaluate.py) averaged over the 16 test
simulations of each seed, then mean +- standard deviation (ddof = 1) over the three seeds;
in parentheses the RMSE (mean over simulations, then over seeds). Last row: mean over channels.
Also gives the ratio quoted in the SI text (pointwise relative vs Eq. (5): "about 20 times larger").

Input  : results/numbers/loss_ablation_per_sample.csv (experiments/loss_ablation/evaluate.py)
Outputs: results/numbers/tableS2.csv, results/numbers/tableS2.json (text number, check against the published table)

    python tables/tableS2.py
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUMBERS = os.path.join(REPO, "results", "numbers")
LOSSES = {"pointwise_relative": "Pointwise rel. (Eq. 7)", "mse": "MSE",
          "relative_l2": "Global rel., per channel (Eq. 5)", "joint_relative": "Global rel., joint"}
CHANNELS = ["u_x", "u_y", "s_xx", "s_yy", "s_xy"]
PUBLISHED = {  # Table S2 of the SI: (mean, std, RMSE) per channel and loss
    "pointwise_relative": [(0.0355, 0.0059, 7.2e-4), (0.0890, 0.0095, 4.4e-4), (0.1196, 0.0601, 1.6e-2),
                           (0.4229, 0.0393, 3.4e-2), (0.0866, 0.0253, 5.2e-3)],
    "mse": [(0.0082, 0.0010, 1.1e-4), (0.0113, 0.0011, 3.0e-5), (0.0284, 0.0032, 1.9e-3),
            (0.0280, 0.0034, 6.0e-4), (0.0117, 0.0015, 5.1e-4)],
    "relative_l2": [(0.0045, 0.0003, 7.5e-5), (0.0065, 0.0004, 2.3e-5), (0.0122, 0.0006, 1.7e-3),
                    (0.0083, 0.0006, 4.1e-4), (0.0069, 0.0003, 4.1e-4)],
    "joint_relative": [(0.0047, 0.0006, 8.9e-5), (0.0072, 0.0006, 2.6e-5), (0.0156, 0.0010, 1.8e-3),
                       (0.0137, 0.0008, 4.9e-4), (0.0070, 0.0005, 4.2e-4)]}
PUBLISHED_MEAN = {"pointwise_relative": 0.1507, "mse": 0.0175, "relative_l2": 0.0077, "joint_relative": 0.0096}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per_sample", default=os.path.join(NUMBERS, "loss_ablation_per_sample.csv"))
    parser.add_argument("--out", default=os.path.join(NUMBERS, "tableS2"), help="output prefix (.csv, .json)")
    args = parser.parse_args()

    seed_means = pd.read_csv(args.per_sample).groupby(["loss", "seed", "channel"])[["rel_l2", "rmse"]].mean()
    rows, check = [], {}
    for loss, label in LOSSES.items():
        per_seed = seed_means.loc[loss]
        rel = per_seed["rel_l2"].unstack("channel")[CHANNELS]       # [seed, channel]
        rmse = per_seed["rmse"].unstack("channel")[CHANNELS].mean()
        for c, ch in enumerate(CHANNELS):
            row = dict(loss=label, channel=ch, rel_l2_mean=rel[ch].mean(), rel_l2_std=rel[ch].std(ddof=1),
                       rmse_mean=rmse[ch])
            rows.append(row)
            pub = PUBLISHED[loss][c]
            check[f"{loss}/{ch}"] = dict(reproduced=[round(row[k], 6) for k in ("rel_l2_mean", "rel_l2_std", "rmse_mean")],
                                         published=list(pub),
                                         match=bool(np.allclose([row["rel_l2_mean"], row["rel_l2_std"]], pub[:2], atol=5e-5)
                                                    and f"{row['rmse_mean']:.1e}" == f"{pub[2]:.1e}"))
        mean = rel.mean(axis=1).mean()                                 # channel average, mean over seeds
        rows.append(dict(loss=label, channel="mean", rel_l2_mean=mean, rel_l2_std=np.nan, rmse_mean=np.nan))
        check[f"{loss}/mean"] = dict(reproduced=round(mean, 6), published=PUBLISHED_MEAN[loss],
                                     match=bool(abs(mean - PUBLISHED_MEAN[loss]) <= 5e-5))

    table = pd.DataFrame(rows)
    means = table[table.channel == "mean"].set_index("loss")["rel_l2_mean"]
    ratio = means[LOSSES["pointwise_relative"]] / means[LOSSES["relative_l2"]]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out + ".csv", index=False, float_format="%.6g")
    with open(args.out + ".json", "w") as f:
        json.dump({"text_ratio_pointwise_over_eq5": dict(reproduced=round(float(ratio), 2), published="about 20"),
                   "all_entries_match_published": all(v["match"] for v in check.values()),
                   "check": check}, f, indent=1)

    for _, r in table.iterrows():
        std = "" if np.isnan(r.rel_l2_std) else f" +- {r.rel_l2_std:.4f}"
        rmse = "" if np.isnan(r.rmse_mean) else f" ({r.rmse_mean:.1e})"
        print(f"{r.loss:34s} {r.channel:5s} {r.rel_l2_mean:.4f}{std}{rmse}")
    print(f"pointwise / Eq. (5), channel mean: {ratio:.1f}  (SI text: about 20)")
    print("all entries match the published table:", all(v["match"] for v in check.values()))


if __name__ == "__main__":
    main()
