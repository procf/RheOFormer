#!/usr/bin/env bash
# Regenerate every figure and table of the paper from the released predictions and checkpoints (CPU, ~10 min).
#
#   bash reproduce_figures.sh          (from the repository root, after unpacking the Zenodo archive)
#
# Outputs: results/figures/*.png|pdf and results/numbers/*.csv|json. See REPRODUCE.md for the details of each step
# and for regenerating the predictions or retraining the models.
set -euo pipefail
cd "$(dirname "$0")"

# Main text
for f in fig2 fig3 fig4 fig5 fig6; do python figures/$f.py; done

# SI figures that read prediction files directly
for f in figS1 figS2 figS3 figS4 figS5 figS6 figS7 figS8 figS9 figS10 figS11 figS12 figS18; do python figures/$f.py; done
python tables/tableS1.py

# SI Section B: loss ablation
python experiments/loss_ablation/evaluate.py
python tables/tableS2.py
python tables/tableS3.py
python figures/figS13.py

# SI Section C: neural-operator baselines (evaluates the checkpoints)
python experiments/neural_operator_baselines/evaluate.py
python tables/tableS4.py

# SI Section D: interpolation baseline
python experiments/interpolation_baseline/evaluate_contraction.py
python tables/tableS5.py
python experiments/interpolation_baseline/evaluate_wake.py
python experiments/interpolation_baseline/section_d_numbers.py
for f in figS14 figS15 figS16; do python figures/$f.py; done

# SI Section E: computational cost (from the recorded measurements)
python tables/tableS6.py

# SI Section F: one model across the Giesekus mobility parameter
python figures/figS17.py
