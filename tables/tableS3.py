"""Table S3: RMSE inside / outside the near-zero regions for the four training losses (SI Section B).

Near-zero region of a test simulation and channel: nodes where |f| < 0.01 max|f| in the ground
truth, the maximum taken over its predicted frames and nodes. RMSE (denormalized fields) inside
and outside that region per simulation, averaged over the 16 test simulations and then over the
three seeds; near-zero fraction = share of (frame, node) points in the region, averaged over the
simulations (it depends on the ground truth only). Also gives the sigma_yy numbers quoted in the
SI text (outside the near-zero regions the pointwise loss is "about 100 times" less accurate than
Eq. (5); inside them the two are "comparable"; "about 90%" of the nodes are near zero).

Input  : results/numbers/loss_ablation_per_sample.csv (experiments/loss_ablation/evaluate.py)
Outputs: results/numbers/tableS3.csv, results/numbers/tableS3.json

    python tables/tableS3.py
"""

import argparse
import json
import os

import pandas as pd

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUMBERS = os.path.join(REPO, "results", "numbers")
LOSSES = {"pointwise_relative": "Pointwise rel.", "mse": "MSE", "relative_l2": "Global rel., per channel",
          "joint_relative": "Global rel., joint"}
CHANNELS = ["u_x", "u_y", "s_xx", "s_yy", "s_xy"]
PUBLISHED_FRACTION = {"u_x": 0.16, "u_y": 0.66, "s_xx": 0.65, "s_yy": 0.90, "s_xy": 0.32}
PUBLISHED = {  # (inside, outside) per loss, channel order as CHANNELS
    "pointwise_relative": [(3.0e-4, 7.7e-4), (2.9e-5, 7.5e-4), (1.2e-3, 2.8e-2), (3.1e-4, 1.5e-1), (7.6e-4, 6.3e-3)],
    "mse": [(8.5e-5, 1.1e-4), (2.0e-5, 4.2e-5), (7.7e-4, 3.0e-3), (3.9e-4, 1.8e-3), (2.8e-4, 5.8e-4)],
    "relative_l2": [(5.1e-5, 7.8e-5), (1.3e-5, 3.6e-5), (4.8e-4, 2.7e-3), (2.2e-4, 1.5e-3), (2.0e-4, 4.8e-4)],
    "joint_relative": [(5.4e-5, 9.4e-5), (1.4e-5, 4.1e-5), (5.5e-4, 2.9e-3), (2.8e-4, 1.7e-3), (1.9e-4, 4.9e-4)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per_sample", default=os.path.join(NUMBERS, "loss_ablation_per_sample.csv"))
    parser.add_argument("--out", default=os.path.join(NUMBERS, "tableS3"), help="output prefix (.csv, .json)")
    args = parser.parse_args()

    df = pd.read_csv(args.per_sample)
    rmse = (df.groupby(["loss", "seed", "channel"])[["rmse_nearzero", "rmse_bulk"]].mean()
            .groupby(["loss", "channel"]).mean())
    fraction = df.groupby(["loss", "seed", "channel"])["nearzero_frac"].mean().groupby("channel")
    assert (fraction.max() - fraction.min()).max() < 1e-12, "near-zero fraction must not depend on the run"
    fraction = fraction.mean()

    rows, check = [], {}
    for c, ch in enumerate(CHANNELS):
        row = dict(channel=ch, nearzero_fraction=fraction[ch])
        for loss, label in LOSSES.items():
            inside, outside = rmse.loc[(loss, ch)]
            row[f"{label} inside"], row[f"{label} outside"] = inside, outside
            pub = PUBLISHED[loss][c]
            check[f"{loss}/{ch}"] = dict(reproduced=[float(f"{inside:.3g}"), float(f"{outside:.3g}")], published=list(pub),
                                         match=f"{inside:.1e}" == f"{pub[0]:.1e}" and f"{outside:.1e}" == f"{pub[1]:.1e}")
        check[f"fraction/{ch}"] = dict(reproduced=round(fraction[ch], 4), published=PUBLISHED_FRACTION[ch],
                                       match=f"{fraction[ch]:.2f}" == f"{PUBLISHED_FRACTION[ch]:.2f}")
        rows.append(row)
    table = pd.DataFrame(rows)

    syy_l1, syy_l3 = rmse.loc[("pointwise_relative", "s_yy")], rmse.loc[("relative_l2", "s_yy")]
    text = {"s_yy_nearzero_fraction": dict(reproduced=round(fraction["s_yy"], 3), published="about 90%"),
            "s_yy_outside_ratio_pointwise_over_eq5": dict(reproduced=round(syy_l1.rmse_bulk / syy_l3.rmse_bulk, 1),
                                                          published="about 100"),
            "s_yy_inside_ratio_pointwise_over_eq5": dict(reproduced=round(syy_l1.rmse_nearzero / syy_l3.rmse_nearzero, 2),
                                                         published="comparable")}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    table.to_csv(args.out + ".csv", index=False, float_format="%.4g")
    with open(args.out + ".json", "w") as f:
        json.dump({"text": text, "all_entries_match_published": all(v["match"] for v in check.values()),
                   "check": check}, f, indent=1)

    for r in rows:
        print(f"{r['channel']:5s} {r['nearzero_fraction']:.2f}  " + "  ".join(
            f"{r[f'{label} inside']:.1e} / {r[f'{label} outside']:.1e}" for label in LOSSES.values()))
    for k, v in text.items():
        print(k, v)
    print("all entries match the published table:", all(v["match"] for v in check.values()))


if __name__ == "__main__":
    main()
