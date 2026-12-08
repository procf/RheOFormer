"""Numbers quoted in SI Section D, recomputed from the evaluation files, with the published values.

Contraction (16 Oldroyd-B / 4 Giesekus test cases):
    persistence error range over the five fields, and RheOFormer / persistence at N_train >= 32
Wake, N_train = 25 (main model wake_N25, all 24 test cases):
    u_y full-field and last-quarter error, RheOFormer vs interpolation; underestimate of the downstream
    u_y fluctuation amplitude (x = 1.5-3.95 cm on y = 0.15 cm) by the interpolation at Wi = 0.94
Wake, seven N = 25 models (18 shedding cases, Wi >= 0.4): per model the ratio of the mean errors
    RheOFormer / interpolation, then mean +- std (ddof = 0) over the models; u_y fluctuation energy kept.
Wake and contraction errors are given with Eq. 5 (norm over frames and nodes; the measure of the published
Section D values) and, where it differs, with the frame-averaged E_c of Section III.C.

Inputs   results/numbers/interp_contraction.csv, interp_wake_N25_metrics.csv, interp_wake_N25_amplitude.csv
Outputs  results/numbers/section_d_numbers.json

    python experiments/interpolation_baseline/section_d_numbers.py
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
NUMBERS = os.path.join(REPO, "results", "numbers")
CHANNELS = ("u_x", "u_y", "s_xx", "s_yy", "s_xy")
STEADY = 0.4


def read(name):
    with open(os.path.join(NUMBERS, name)) as f:
        return list(csv.DictReader(f))


def entry(value, published=None):
    e = {"value": value}
    if published is not None:
        e["published"] = published
        e["deviation"] = float(np.max(np.abs(np.subtract(value, published))))
    return e


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    out = {}

    # contraction: mean over test cases per channel
    con = defaultdict(list)
    for r in read("interp_contraction.csv"):
        con[(r["model"], r["method"], r["measure"])].append([float(r[c]) for c in CHANNELS])
    con = {k: np.mean(v, axis=0) for k, v in con.items()}
    for measure in ("eq5", "Ec"):
        ob = con[("contraction_oldroydb_N64", "persistence", measure)]
        for n in (8, 16, 32):   # the Oldroyd-B models share one test set, so persistence is the same for all N
            assert np.allclose(con[(f"contraction_oldroydb_N{n}", "persistence", measure)], ob)
        ratio = [ob / con[(f"contraction_oldroydb_N{n}", "RheOFormer", measure)] for n in (32, 64)]
        gie_p = con[("contraction_giesekus", "persistence", measure)]
        gie_r = con[("contraction_giesekus", "RheOFormer", measure)]
        out[f"contraction_{measure}"] = {
            "oldroydb_persistence_per_channel": entry(ob.round(4).tolist()),
            "oldroydb_persistence_range": entry([float(ob.min()), float(ob.max())], [0.025, 0.065]),
            "oldroydb_persistence_over_rheoformer_N32_N64_range": entry([float(np.min(ratio)), float(np.max(ratio))], [4, 10]),
            "giesekus_persistence_range": entry([float(gie_p.min()), float(gie_p.max())], [0.12, 0.29]),
            "giesekus_rheoformer_range": entry([float(gie_r.min()), float(gie_r.max())], [0.011, 0.015])}

    # wake
    W = defaultdict(lambda: defaultdict(list))      # (metric, channel, model, method) -> {Wi: value}
    for r in read("interp_wake_N25_metrics.csv"):
        W[(r["metric"], r["channel"], r["model"], r["method"])][float(r["Wi"])] = float(r["value"])
    mean = lambda metric, ch, model, method, wmin=0.0: float(np.mean(  # noqa: E731
        [v for w, v in W[(metric, ch, model, method)].items() if w >= wmin]))
    models = sorted({k[2] for k in W})
    main_ = {}
    for metric, pub in (("full", [0.208, 0.119]), ("full_Ec", None), ("last25", [0.320, 0.140])):
        main_[f"u_y_{metric}_interpolation_rheoformer"] = entry(
            [mean(metric, "u_y", "wake_N25", "interpolation"), mean(metric, "u_y", "wake_N25", "RheOFormer")], pub)
    amp = read("interp_wake_N25_amplitude.csv")
    x = np.array([float(r["x_cm"]) for r in amp])
    down = (x >= 1.5) & (x <= 3.95)
    ex, b = (np.array([float(r[k]) for r in amp])[down] for k in ("exact_cm_s", "interpolation_cm_s"))
    under = 100 * (ex - b) / ex
    main_["interpolation_amplitude_underestimate_pct_Wi0.94"] = entry([float(under.min()), float(under.max())], [15, 40])
    out["wake_N25_main_model"] = main_

    def ratio_stats(metric, ch, pub=None):
        r = np.array([mean(metric, ch, m, "RheOFormer", STEADY) / mean(metric, ch, m, "interpolation", STEADY) for m in models])
        return entry([float(r.mean()), float(r.std())], pub)
    ens = {"models": models,
           "amp_ratio_u_y": ratio_stats("amp", "u_y", [0.30, 0.15]),
           "amp_ratio_u_x": ratio_stats("amp", "u_x", [0.53, 0.09]),
           "freq_ratio_u_y": ratio_stats("freq_err_Hz", "u_y", [0.46, 0.11]),
           "u_y_fluctuation_energy_rheoformer_interpolation": entry(
               [float(np.mean([mean("amp_ratio", "u_y", m, k, STEADY) for m in models])) for k in ("RheOFormer", "interpolation")],
               [0.987, 0.81])}
    for metric in ("full", "last25", "freq_err_Hz", "amp"):
        ens[f"ratio_{metric}_per_field"] = {ch: ratio_stats(metric, ch) for ch in CHANNELS}
    lq = [ens["ratio_last25_per_field"][c]["value"][0] for c in ("u_x", "u_y", "s_xx", "s_xy")]
    ens["last25_ratio_range_ux_uy_sxx_sxy"] = entry([min(lq), max(lq)], [0.57, 0.87])
    ens["last25_ratio_syy"] = entry(ens["ratio_last25_per_field"]["s_yy"]["value"][0], 0.98)
    out["wake_N25_seven_models"] = ens

    with open(os.path.join(NUMBERS, "section_d_numbers.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
