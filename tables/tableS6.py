"""Table S6 and Eq. (S5): computational cost of the Oldroyd-B canonical flows (SI Section E).

    python tables/tableS6.py                       # from the original measurements (published values)
    python tables/tableS6.py --measured results/numbers/cost_{id}.json   # inference/memory re-measured

Quantities (per flow; "a / b" = N_train at which accuracy saturates / full training set):
  C_sim     mean (range) COMSOL wall time of one simulation      comsol_timings.csv (author input)
  f_in      C_short / C_sim, simulation up to the last input frame (author input)
  C_train   wall time of a complete training run, one H200, TF32 (original training logs, see below)
  C_inf     ms per query, batch 1, full trajectory, mean +- std over test set x 5 repeats
  memory    peak GPU memory, training (full output window, batch 4) / inference (batch 1)
  cost reduction per query = C_sim / (f_in C_sim + C_inf)
  N* (Eq. S5) = (N_train C_sim + C_train) / ((1 - f_in) C_sim - C_inf)
Also prints the rheometric comparison: ODE solve on CPU vs RheOFormer (Table S4 timing).

Inputs (experiments/computational_cost/):
  comsol_timings.csv                         C_sim and f_in (not reproducible by code)
  original_measurements/train_*_tf32_logging_info.txt
      complete TF32 training runs on one H200 (2026-11-16, original training script with the
      debugging switches removed; contraction N = 32, 20,000 iterations; wake N = 50, 40,000).
      C_train = last minus first time stamp of the log. A training step costs the same for any
      N (same mesh, batch and output length), so these runs also give C_train for N = 64, 200.
  original_measurements/inference_h200_job11912727.jsonl   C_inf (precision "tf32" rows)
  original_measurements/memory_h200_job12135103.json       peak memory (N = 32 and N = 50 rows)
  original_measurements/odeint_cpu_job12134968.json        ODE solve times
  results/numbers/tableS4_timing.json                      RheOFormer 1D inference time
  --measured: JSON files of experiments/computational_cost/measure_flow2d.py; their C_inf and
  memory replace the original ones (C_train stays the logged wall time).
Outputs: results/numbers/tableS6.csv, results/numbers/tableS6.json

Re-measuring C_train: time a full training with TF32 matrix products on one H200,
    python scripts/train_flow2d.py --config configs/flow2d/contraction_oldroydb_N32.yaml --out runs/cost_N32 --tf32
(--tf32 overrides `training.tf32`). The released configs keep `tf32: false`, the precision in
which the published 2D models were trained; those original runs were slower (fp32 with
debugging switches on, 1.8-6.5 h) and are not what Table S6 reports.
"""

import argparse
import csv
import json
import os
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
COST = os.path.join(REPO, "experiments", "computational_cost")
ORIG = os.path.join(COST, "original_measurements")
NUMBERS = os.path.join(REPO, "results", "numbers")

FLOWS = {  # flow -> (case name in the original files, N_train saturated / full, iterations, log)
    "contraction_oldroydb": ("contraction", (32, 64), 20000, "train_contraction_oldroydb_N32_tf32_logging_info.txt"),
    "wake_oldroydb": ("wake", (50, 200), 40000, "train_wake_N50_tf32_logging_info.txt"),
}
# The SI quotes memory in "GB" = MiB / 1000 of torch.cuda.max_memory_allocated (see the report).
MEM_UNIT = 1000.0


def log_wall_time_s(path):
    stamps = [datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f") for line in open(path) if line[:2] == "20"]
    return (stamps[-1] - stamps[0]).total_seconds()


def original_inference_and_memory(case, n_sat):
    inf = [json.loads(line) for line in open(os.path.join(ORIG, "inference_h200_job11912727.jsonl"))]
    inf = next(r for r in inf if r["case"] == case and r["mode"] == "infer" and r["precision"] == "tf32")
    mem = json.load(open(os.path.join(ORIG, "memory_h200_job12135103.json")))["rows"]
    mem = next(r for r in mem if r["case"] == case and r["N_train"] == n_sat)
    return dict(ms_mean=inf["ms_mean"], ms_std=inf["ms_std"],
                train_mem_MiB=mem["train_full"]["peak_alloc_MiB"], infer_mem_MiB=mem["infer_bs1"]["peak_alloc_MiB"])


def measured_inference_and_memory(path):
    r = json.load(open(path))
    return dict(ms_mean=r["inference"]["ms_mean"], ms_std=r["inference"]["ms_std"],
                train_mem_MiB=r["train_full_window"]["peak_alloc_MiB"],
                infer_mem_MiB=r["inference"]["peak_alloc_MiB"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measured", help="pattern of measure_flow2d.py outputs with {id}, e.g. "
                                           "results/numbers/cost_{id}.json (ids: <flow>_N32, wake_N50)")
    args = parser.parse_args()

    comsol = {r["flow"]: r for r in csv.DictReader(open(os.path.join(COST, "comsol_timings.csv")))}
    rows, out = [], {}
    for flow, (case, n_train, iters, log) in FLOWS.items():
        c = comsol[flow]
        c_sim, f_in = float(c["C_sim_mean_s"]), float(c["f_in"])
        c_train = log_wall_time_s(os.path.join(ORIG, log))
        if args.measured:
            model_id = {"contraction": f"contraction_oldroydb_N{n_train[0]}", "wake": f"wake_N{n_train[0]}"}[case]
            m = measured_inference_and_memory(args.measured.format(id=model_id))
        else:
            m = original_inference_and_memory(case, n_train[0])
        c_inf = m["ms_mean"] / 1e3
        reduction = c_sim / (f_in * c_sim + c_inf)
        n_star = [(n * c_sim + c_train) / ((1 - f_in) * c_sim - c_inf) for n in n_train]
        sim_frac = float(c["t_last_input_s"]) / float(c["t_end_s"])
        out[flow] = dict(C_sim_s=c_sim, C_sim_range_s=[float(c["C_sim_min_s"]), float(c["C_sim_max_s"])],
                         input_frames=int(c["input_frames"]), predicted_frames=int(c["predicted_frames"]),
                         input_sim_time_fraction=sim_frac, f_in=f_in, N_train=list(n_train),
                         data_generation_h=[n * c_sim / 3600 for n in n_train], iterations=iters,
                         C_train_h=c_train / 3600, C_inf_ms=[m["ms_mean"], m["ms_std"]],
                         peak_memory_MiB=[m["train_mem_MiB"], m["infer_mem_MiB"]],
                         cost_reduction_per_query=reduction, N_star=n_star,
                         upfront_cost_h=(n_train[0] * c_sim + c_train) / 3600)
        rows += [
            (flow, "C_sim per simulation [s]", f"{c_sim:.0f} ({c['C_sim_min_s']}-{c['C_sim_max_s']})"),
            (flow, "Input / predicted snapshots", f"{c['input_frames']} / {c['predicted_frames']}"),
            (flow, "Simulated time covered by the input snapshots", f"{100 * sim_frac:.0f}%"),
            (flow, "f_in (wall-clock)", f"{f_in:.2f}"),
            (flow, "N_train", f"{n_train[0]} / {n_train[1]}"),
            (flow, "Data generation, N_train C_sim [h]", " / ".join(f"{h:.2f}" if h < 1 else f"{h:.1f}"
                                                                  for h in (n * c_sim / 3600 for n in n_train))),
            (flow, "Training iterations (batch size 4)", f"{iters:,}"),
            (flow, "C_train [h]", f"{c_train / 3600:.2f}"),
            (flow, "C_inf per query [ms]", f"{m['ms_mean']:.1f} +- {m['ms_std']:.1f}"),
            (flow, "Peak GPU memory, training / inference [GB]",
             f"{m['train_mem_MiB'] / MEM_UNIT:.1f} / {m['infer_mem_MiB'] / MEM_UNIT:.2f}"),
            (flow, "Cost reduction per query", f"{reduction:.2f}" if reduction < 2 else f"{reduction:.1f}"),
            (flow, "N*", " / ".join(f"{round(n, -1 if n < 1000 else -2):.0f}" for n in n_star)),
        ]

    ode = json.load(open(os.path.join(ORIG, "odeint_cpu_job12134968.json")))
    s4 = json.load(open(os.path.join(NUMBERS, "tableS4_timing.json")))
    rheo = next(r for r in s4 if r["model"] == "rheoformer")
    out["rheometric"] = dict(ode_cpu_ms={k: 1e3 * ode[k]["A_odeint_only"]["mean_s"] for k in ("TEVP", "Giesekus")},
                             rheoformer_tevp_gpu_ms=rheo["inference_bs1_ms"])
    print(f"{'quantity':48s} {'contraction':>16s} {'obstacle':>16s}")
    for (_, name, a), (_, _, b) in zip(rows[:12], rows[12:]):
        print(f"{name:48s} {a:>16s} {b:>16s}")
    print("Rheometric: ODE solve on CPU " + ", ".join(f"{k} {v:.2f} ms" for k, v in out["rheometric"]["ode_cpu_ms"].items())
          + f"; RheOFormer (TEVP, batch 1, GPU) {out['rheometric']['rheoformer_tevp_gpu_ms']:.2f} ms")

    os.makedirs(NUMBERS, exist_ok=True)
    with open(os.path.join(NUMBERS, "tableS6.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("flow", "quantity", "value")] + rows)
    with open(os.path.join(NUMBERS, "tableS6.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
