"""Table S5: relative L2 error of the contraction flows, RheOFormer / linear interpolation in Wi (SI Section D).

E_c of Section III.C (norm over all nodes of each predicted frame, averaged over the predicted frames), averaged
over the held-out test cases (Oldroyd-B: 16 per model; Giesekus: 4); "mean" is the average over the five channels.
Values below 0.001 are printed with four decimals, as in the paper.

Inputs   results/numbers/interp_contraction.csv   (experiments/interpolation_baseline/evaluate_contraction.py)
Outputs  results/numbers/tableS5.csv, results/numbers/tableS5.tex

    python tables/tableS5.py
"""

import argparse
import csv
import os

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUMBERS = os.path.join(REPO, "results", "numbers")
CHANNELS = ("u_x", "u_y", "s_xx", "s_yy", "s_xy")
ROWS = [("Oldroyd-B", f"contraction_oldroydb_N{n}") for n in (8, 16, 32, 64)] + [("Giesekus", "contraction_giesekus")]
PUBLISHED = {  # Table S5 as printed: RheOFormer / interpolation for u_x, u_y, s_xx, s_yy, s_xy, mean
    "contraction_oldroydb_N8": "0.059/0.004 0.064/0.018 0.136/0.070 0.135/0.117 0.072/0.026 0.093/0.047",
    "contraction_oldroydb_N16": "0.006/0.001 0.008/0.005 0.018/0.018 0.015/0.027 0.009/0.007 0.011/0.012",
    "contraction_oldroydb_N32": "0.004/0.0003 0.006/0.001 0.011/0.004 0.008/0.006 0.007/0.002 0.007/0.003",
    "contraction_oldroydb_N64": "0.004/0.0002 0.006/0.0004 0.011/0.002 0.008/0.002 0.007/0.001 0.007/0.001",
    "contraction_giesekus": "0.010/0.0006 0.011/0.001 0.013/0.003 0.014/0.003 0.015/0.004 0.013/0.002"}


def fmt(v):
    return f"{v:.3f}" if v >= 0.00095 else f"{v:.4f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--errors", default=os.path.join(NUMBERS, "interp_contraction.csv"))
    p.add_argument("--out", default=os.path.join(NUMBERS, "tableS5"), help="output prefix (.csv, .tex)")
    args = p.parse_args()
    err, ntrain = {}, {}
    with open(args.errors) as f:
        for r in csv.DictReader(f):
            if r["measure"] == "Ec" and r["method"] in ("RheOFormer", "interpolation"):
                err.setdefault((r["model"], r["method"]), []).append([float(r[c]) for c in CHANNELS])
                ntrain[r["model"]] = int(r["n_train"])
    table, lines, mismatches = [], [], 0
    for case, model in ROWS:
        m = {k: np.mean(err[(model, k)], axis=0) for k in ("RheOFormer", "interpolation")}
        m = {k: np.append(v, v.mean()) for k, v in m.items()}
        cells = [f"{fmt(a)} / {fmt(b)}" for a, b in zip(m["RheOFormer"], m["interpolation"])]
        for k in m:
            table.append(dict(case=case, model=model, n_train=ntrain[model], method=k, n_test=len(err[(model, k)]),
                              **{c: f"{v:.6g}" for c, v in zip(CHANNELS + ("mean",), m[k])}))
        printed = [c.replace(" ", "") for c in cells]
        bad = [i for i, (a, b) in enumerate(zip(printed, PUBLISHED[model].split())) if a != b]
        mismatches += len(bad)
        print(f"{model:26s} " + "  ".join(cells) + ("" if not bad else f"   differs from published in cells {bad}"))
        lines.append(f"{case if model.endswith(('N8', 'giesekus')) else '':10s} & {ntrain[model]} & " + " & ".join(cells) + r" \\")
    print(f"cells differing from the published table: {mismatches} of {6 * len(ROWS)}")
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with open(args.out + ".tex", "w") as f:
        f.write("\\begin{tabular}{llcccccc}\n\\hline\n & $N_{\\rm train}$ & $u_x$ & $u_y$ & $\\sigma_{xx}$ & "
                "$\\sigma_{yy}$ & $\\sigma_{xy}$ & mean \\\\\n\\hline\n" + "\n".join(lines) + "\n\\hline\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
