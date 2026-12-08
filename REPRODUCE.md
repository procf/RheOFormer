# Reproducing the paper

All commands run from the repository root, after `pip install -r requirements.txt` and unpacking the Zenodo
archive (`data/`, `checkpoints/`, `predictions/`). Figure and table scripts run on a CPU in seconds and read only
`predictions/` and `results/numbers/`; they write `results/figures/<name>.png|pdf` and `results/numbers/<name>.csv|json`.
Steps marked GPU are faster on a GPU but also run on a CPU.

There are three levels of reproduction:

1. **Figures and tables from the released predictions**: run the scripts in the tables below.
2. **Predictions from the released checkpoints** (GPU): section "Predictions".
3. **Retraining the models** (GPU): section "Training". Training is not bit-for-bit deterministic on GPUs, so
   retrained models reproduce the published errors statistically (within the seed-to-seed spread), not exactly.

Every released checkpoint stores its training config and a `provenance` entry naming the original file it was
converted from (`tools/export_checkpoint.py`).

## Main text

| Item | Script | Inputs | Notes |
|---|---|---|---|
| Fig. 2 | `figures/fig2.py` | `predictions/rheometric/tevp_fig2_*` | TEVP, N_train = 1000 |
| Fig. 3 | `figures/fig3.py` | `predictions/rheometric/giesekus_fig3_*` | Giesekus, N_train = 7000; panel (e) is N1 = σ22 − σ11 |
| Fig. 4 | `figures/fig4.py` | `predictions/flow2d/contraction_oldroydb_N64.npz`, `contraction_giesekus.npz` | also prints the Giesekus errors quoted in Section III.B |
| Fig. 5 | `figures/fig5.py` | `predictions/flow2d/wake_fig5.npz` | Wi = 0.94 |
| Fig. 6 | `figures/fig6.py` | `predictions/rheometric/*_startup_shear*, *_simple_shear*, *_grf_S*`; `predictions/flow2d/contraction_oldroydb_N{8,16,32,64}.npz`, `contraction_oldroydb_sparse.npz` | |
| Section III.C, multi-α numbers | `figures/figS17.py` | see Fig. S17 | printed and in `results/numbers/figS17.json` |

## Supplementary Information

| Item | Script | Inputs |
|---|---|---|
| Table S1 | `tables/tableS1.py` | `predictions/flow2d/contraction_oldroydb_N64.npz`, `contraction_giesekus.npz`, `wake_fig5.npz` |
| Fig. S1 | `figures/figS1.py` | `predictions/flow2d/wake_fig5.npz` |
| Figs. S2, S3 | `figures/figS2.py`, `figS3.py` | `predictions/rheometric/tevp_N*_{startup_shear,oscillatory}.npz` |
| Figs. S4, S5 | `figures/figS4.py`, `figS5.py` | `predictions/rheometric/giesekus_N*_simple_shear.npz` |
| Figs. S6, S7 | `figures/figS6.py`, `figS7.py` | `predictions/flow2d/wake_N{15,25,50,100,200}.npz` |
| Figs. S8–S11 | `figures/figS8.py` … `figS11.py` | `predictions/rheometric/{tevp_N1000,giesekus_N7000}_grf_S*.npz` |
| Fig. S12 | `figures/figS12.py` | `predictions/flow2d/wake_sparse.npz` |
| Section B: Fig. S13, Tables S2, S3 | `experiments/loss_ablation/evaluate.py`, then `tables/tableS2.py`, `tables/tableS3.py`, `figures/figS13.py` | `predictions/loss_ablation/*.npz`; training curves `results/numbers/loss_ablation_history/` |
| Section C: Table S4 | `experiments/neural_operator_baselines/evaluate.py`, then `tables/tableS4.py` | `checkpoints/baselines/*.pt` (evaluation runs on CPU) |
| Section D: Table S5 | `experiments/interpolation_baseline/evaluate_contraction.py`, then `tables/tableS5.py` | `predictions/flow2d/contraction_*.npz`, `data/` |
| Section D: Figs. S14–S16 and text numbers | `experiments/interpolation_baseline/evaluate_wake.py`, `experiments/interpolation_baseline/section_d_numbers.py`, then `figures/figS14.py`, `figS15.py`, `figS16.py` | `predictions/flow2d/wake_N25*.npz`, `data/` |
| Section E: Table S6 | `tables/tableS6.py` | `experiments/computational_cost/original_measurements/`, `comsol_timings.csv` |
| Section F: Fig. S17 | `experiments/multialpha/evaluate.py` (GPU), then `figures/figS17.py` | `checkpoints/multialpha/*.pt` |
| Fig. S18 | `figures/figS18.py` | `predictions/flow2d/contraction_giesekus.npz` |
| Movie S1 | `figures/movieS1.py` | `predictions/flow2d/contraction_giesekus.npz` (needs ffmpeg with libx264) |
| Movies S2, S3 | `figures/movies_S2_S3.py` | `predictions/flow2d/wake_fig5.npz` |

## Predictions (GPU)

```bash
# Rheometric flows: every file in predictions/rheometric/
bash experiments/rheometric_evaluation/run_all.sh

# 2D flows: one file per model, the "test" list of its split file
for m in contraction_oldroydb_N8 contraction_oldroydb_N16 contraction_oldroydb_N32 contraction_oldroydb_N64 \
         contraction_oldroydb_sparse contraction_giesekus wake_N15 wake_N25 wake_N50 wake_N100 wake_N200 \
         wake_fig5 wake_sparse wake_N25_ctrl wake_N25_anchored_s0 wake_N25_anchored_s1 wake_N25_anchored_s2 \
         wake_N25_anchored_s3 wake_N25_anchored_s4; do
  python scripts/predict_flow2d.py --checkpoint checkpoints/flow2d/$m.pt --out predictions/flow2d/$m.npz
done

# Loss ablation (SI Section B)
for f in checkpoints/loss_ablation/*.pt; do
  python scripts/predict_flow2d.py --checkpoint $f --out predictions/loss_ablation/$(basename $f .pt).npz
done
```

The released 2D predictions were computed on NVIDIA H200 GPUs; on other GPU types the predictions differ by up to
~1e-4 relative (floating-point differences), which does not change any reported number at the printed precision.

## Training (GPU)

| Models | Command |
|---|---|
| TEVP, training-set-size study (Figs. 6a, S2, S3; N1000 also Figs. 6c, S8, S9) | `python scripts/train_rheometric.py --config configs/rheometric/tevp.yaml --n_train N --out runs/tevp_N$N` with N ∈ {50, 100, 250, 500, 750, 1000, 7000} |
| Giesekus, training-set-size study (Figs. 6a, S4, S5; N7000 also Figs. 6c, S10, S11) | `python scripts/train_rheometric.py --config configs/rheometric/giesekus.yaml --n_train N --out runs/giesekus_N$N` with N ∈ {100, 250, 500, 1000, 3000, 5000, 7000} |
| Fig. 2 model | `python scripts/train_rheometric.py --config configs/rheometric/tevp.yaml --out runs/tevp_fig2` |
| Fig. 3 model | `python scripts/train_rheometric.py --config configs/rheometric/giesekus_fig3.yaml --out runs/giesekus_fig3` |
| Table S4, RheOFormer rows | `python scripts/train_rheometric.py --config configs/rheometric/tevp.yaml --n_train {1000,250} --seed {0,1,2} --out ...` |
| Table S4, FNO / DeepONet | `python experiments/neural_operator_baselines/train.py --variant {fno_ref1,fno_pm,deeponet_pm} [--loss eq5] --n_train {1000,250} --seed {0,1,2} --out checkpoints/baselines/<name>.pt` |
| Fig. S17 | `python experiments/multialpha/generate_data.py train --config configs/rheometric/giesekus_multialpha[_sparse].yaml`, `generate_data.py test`, then `python experiments/multialpha/train.py --config configs/rheometric/giesekus_multialpha[_sparse\|_noalpha].yaml --out runs/...` |
| Every 2D model | `python scripts/train_flow2d.py --config configs/flow2d/<model>.yaml --out runs/<model>` |
| Loss ablation | `python scripts/train_flow2d.py --config configs/flow2d/loss_ablation/<loss>_s<seed>.yaml --out runs/...`; `figures/figS13.py --history runs/` plots the logged training curves |
| Table S6 training time | add `--tf32` to `scripts/train_flow2d.py` (the published timings used TF32 on one H200) |

Training times on one H200: rheometric models 1–5 min; 2D models 0.5–2 h.

## Notes on the released models

* **Rheometric checkpoints that were not retrained.** The training-set-size models (`checkpoints/rheometric/tevp_N*`,
  `giesekus_N*`), the RheOFormer rows of Table S4 and the multi-α models were trained with an earlier version of
  `train_rheometric.py` whose loss also contained a derivative-matching term (weight 1e-3, recorded in each
  checkpoint's `provenance`). That term is not part of the released code; retraining with the released code gives
  statistically equivalent models.
* **Fig. 2 and Fig. 3 models** (`tevp_fig2`, `giesekus_fig3`) were retrained with the released code; the published
  figures came from earlier, unsaved runs of the same configuration, so the released panels agree with the
  published ones qualitatively but not pixel for pixel.
* **Giesekus contraction model**: the released checkpoint is iteration 22001 of a 40000-iteration OneCycle schedule
  (`training.schedule_iters` in its config), as published.
* **Data**: see `data/README.md` (Zenodo) for the Wi conventions and the two wake parameter sweeps.
