#!/usr/bin/env bash
# Regenerate every rheometric prediction file used by Figs. 2, 3, 6(a,c), S2-S5 and S8-S11.
#
#   bash experiments/rheometric_evaluation/run_all.sh        (from the repository root)
#
# Inputs : checkpoints/rheometric/*.pt
# Outputs: predictions/rheometric/*.npz (inputs, ground_truth, predictions, time; physical units)
# Test inputs are drawn with --seed 0 --n_test 20 (as the original result files) except where noted.
set -euo pipefail
cd "$(dirname "$0")/../.."
CKPT=checkpoints/rheometric
OUT=predictions/rheometric
run() { python scripts/evaluate_rheometric.py --checkpoint "$CKPT/$1.pt" --protocol "$2" --out "$OUT/$3.npz" "${@:4}"; }

# Training-set-size study: Fig. 6(a), S2, S3 (TEVP) and S4, S5 (Giesekus)
for n in 50 100 250 500 1000 7000; do
  run tevp_N$n startup_shear tevp_N${n}_startup_shear --n_test 20 --seed 0
  run tevp_N$n oscillatory tevp_N${n}_oscillatory --n_test 20 --seed 0
done
for n in 100 250 500 1000 3000 7000; do
  run giesekus_N$n simple_shear giesekus_N${n}_simple_shear --n_test 20 --seed 0
done

# GRF output-scale extrapolation: Fig. 6(c), S8-S11
for s in 0.5 0.75 1.0 1.25 1.5 2.0 3.0 4.0 5.0 6.0 10.0; do
  run tevp_N1000 grf tevp_N1000_grf_S$s --n_test 20 --seed 0 --output_scale $s
  run giesekus_N7000 grf giesekus_N7000_grf_S$s --n_test 20 --seed 0 --output_scale $s
done

# Fig. 2: the 1000 GRF training inputs (seed 15 = data.seed_train) and the cos(3t) test
run tevp_fig2 grf tevp_fig2_grf_train --n_test 1000 --seed 15
run tevp_fig2 cosine tevp_fig2_cosine --n_test 1
# Fig. 3: five constant-rate tests, rate = GRF value at t = 0 (seed 5, as in the original notebook)
run giesekus_fig3 fig3_extension giesekus_fig3_extension --n_test 5 --seed 5
run giesekus_fig3 fig3_simple_shear giesekus_fig3_simple_shear --n_test 5 --seed 5
