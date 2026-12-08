"""Table S4: RheOFormer vs FNO and DeepONet on the TEVP rheometric task (SI Section C).

Errors: channel-averaged E_c (lambda, sigma12) per test sample, averaged over the samples of
a test for each seed; the table gives mean +- standard deviation (ddof = 1) over the three
seeds. Times: training [s] and inference [ms, batch 1] for N_train = 1000.
Also prints the two numbers quoted in the SI text: the change of the parameter-matched
FNO's errors when trained with the loss of Eq. (5) compared with the seed-to-seed
spread, and the lambda error on T1 at N_train = 1000.

Inputs:  results/numbers/tableS4_per_sample.csv  (experiments/neural_operator_baselines/evaluate.py)
         results/numbers/tableS4_timing.json     (published timings: one NVIDIA H200, PyTorch 2.2.2,
                                                  measured with experiments/neural_operator_baselines/timing.py's protocol)
Outputs: results/numbers/tableS4.csv, results/numbers/tableS4.tex

    python tables/tableS4.py
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUMBERS = os.path.join(REPO, "results", "numbers")
ROWS = [("rheoformer", "RheOFormer"), ("fno_ref1", "FNO, original recipe"),
        ("fno_pm", "FNO, parameter-matched"), ("deeponet_pm", "DeepONet, parameter-matched")]
TESTS = ("T1", "T2", "T3")


def seed_means(path):
    """{(model, n_train, test): {seed: (mean E_lambda, mean E_sigma12)}}."""
    acc = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            acc[(r["model"], int(r["n_train"]), r["test"])][int(r["seed"])].append(
                (float(r["E_lambda"]), float(r["E_sigma12"])))
    return {k: {s: np.mean(v, axis=0) for s, v in d.items()} for k, d in acc.items()}


def stat(per_seed, channel=None):
    """Mean and std over seeds of the channel average (or of one channel)."""
    vals = [v.mean() if channel is None else v[channel] for v in per_seed.values()]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def sci(n):
    """LaTeX 1.8\\times10^{5} from 179700."""
    exp = int(np.floor(np.log10(n)))
    return f"{n / 10 ** exp:.1f}\\times10^{{{exp}}}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--errors", default=os.path.join(NUMBERS, "tableS4_per_sample.csv"))
    parser.add_argument("--timing", default=os.path.join(NUMBERS, "tableS4_timing.json"))
    parser.add_argument("--out", default=os.path.join(NUMBERS, "tableS4"), help="output prefix (.csv, .tex)")
    args = parser.parse_args()

    E = seed_means(args.errors)
    with open(args.timing) as f:
        timing = {r["model"]: r for r in json.load(f)}

    table = []
    for n_train in (1000, 250):
        for model, label in ROWS:
            row = dict(n_train=n_train, model=label, real_parameters=timing[model]["real_parameters"],
                       n_seeds=len(E[(model, n_train, "T1")]))
            for test in TESTS:
                row[f"{test}_mean"], row[f"{test}_std"] = stat(E[(model, n_train, test)])
            if n_train == 1000:
                row["training_s"] = timing[model]["train_time_full_run_s"]
                row["inference_ms"] = timing[model]["inference_bs1_ms"]
            table.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fields = ["n_train", "model", "real_parameters", "n_seeds"] + [f"{t}_{s}" for t in TESTS for s in ("mean", "std")] \
        + ["training_s", "inference_ms"]
    with open(args.out + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)

    # LaTeX rows; the best (lowest rounded mean) error of each column and N_train in bold.
    lines = []
    for n_train in (1000, 250):
        rows = [r for r in table if r["n_train"] == n_train]
        best = {t: min(round(r[f"{t}_mean"], 3) for r in rows) for t in TESTS}
        for i, r in enumerate(rows):
            cells = [str(n_train) if i == 0 else "", f"{r['model']} (${sci(r['real_parameters'])}$)"]
            for t in TESTS:
                c = f"{r[f'{t}_mean']:.3f} \\pm {r[f'{t}_std']:.3f}"
                cells.append(f"$\\mathbf{{{c}}}$" if round(r[f"{t}_mean"], 3) == best[t] else f"${c}$")
            cells += [f"{r['training_s']:.0f}", f"{r['inference_ms']:.1f}"] if n_train == 1000 else ["--", "--"]
            lines.append(" & ".join(cells) + r" \\")
    with open(args.out + ".tex", "w") as f:
        f.write("% N_train & Model (real parameters) & T1 & T2 & T3 & Training [s] & Inference [ms]\n")
        f.write("\n".join(lines) + "\n")

    print(f"{'N':>5s}  {'model':28s} {'params':>9s}  " + "  ".join(f"{t:>13s}" for t in TESTS) + "  train [s]  infer [ms]")
    for r in table:
        times = f"{r['training_s']:9.0f}  {r['inference_ms']:10.1f}" if r["n_train"] == 1000 else ""
        print(f"{r['n_train']:5d}  {r['model']:28s} {r['real_parameters']:9d}  "
              + "  ".join(f"{r[f'{t}_mean']:.3f} ± {r[f'{t}_std']:.3f}" for t in TESTS) + f"  {times}")
    gpus = sorted({(r["gpu"], r["torch"]) for r in timing.values()})
    print(f"Timing: {gpus}; peak training memory {max(r['train_peak_alloc_MiB'] for r in timing.values()):.0f} MiB")

    print("\nSI text: parameter-matched FNO, loss of Eq. (5) vs its original loss (channel average)")
    for n_train in (1000, 250):
        for t in TESTS:
            (m0, s0), (m1, s1) = stat(E[("fno_pm", n_train, t)]), stat(E[("fno_pm_eq5", n_train, t)])
            print(f"  N={n_train:4d} {t}: original {m0:.4f} ± {s0:.4f}, Eq. (5) {m1:.4f} ± {s1:.4f}, "
                  f"|difference| {abs(m1 - m0):.4f} {'<' if abs(m1 - m0) < max(s0, s1) else '>='} seed std {max(s0, s1):.4f}")
    print("SI text: lambda error on T1, N_train = 1000")
    for model in ("rheoformer", "fno_ref1", "fno_pm", "fno_pm_eq5"):
        print(f"  {model:12s} {stat(E[(model, 1000, 'T1')], channel=0)[0]:.4f}")


if __name__ == "__main__":
    main()
