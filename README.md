# RheOFormer

Code, trained models and results for

> M. Saberi, A. Barati Farimani and S. Jamali, **RheOFormer: A transformer model for simulation of complex fluids and flows**.

RheOFormer is an attention-based neural operator built on OFormer (Li, Meidani & Barati Farimani, 2022). It learns

* **rheometric flows**: the stress response of a constitutive model to an arbitrary deformation-rate history
  (thixotropic elasto-viscoplastic (TEVP) model and tensorial Giesekus model), and
* **canonical flows**: the spatio-temporal evolution of velocity and stress fields on unstructured meshes
  (Oldroyd-B and Giesekus fluids in a 4:1 planar contraction; Oldroyd-B wake behind a triangular obstacle).

Every figure and table of the paper and its Supplementary Information can be regenerated from this repository:
`bash reproduce_figures.sh` rebuilds all of them from the released predictions (CPU, a few minutes), and
[`REPRODUCE.md`](REPRODUCE.md) lists, for each one, the script, the inputs, and how to regenerate the predictions
or retrain the models.

## Repository layout

```
rheoformer/                 the model and everything shared by the experiments
  layers.py                 linear (Fourier/Galerkin) attention, rotary embeddings, Fourier features
  models.py                 Encoder1D / PointWiseDecoder1D (rheometric), IrregSTEncoder2D / IrregSTDecoder2D (2D flows)
  losses.py                 relative L2 loss of Eq. (5) and the losses of the ablation (SI Section B)
  metrics.py                per-channel relative L2 error E_c (Section III.C)
  rheometric.py             GRF inputs and exact TEVP / Giesekus solutions, test protocols
  flows2d.py                2D simulation loader, train/test splits, normalization
  training.py               training loops
  utils.py                  configs, checkpoints, seeds
scripts/                    command-line entry points
  train_rheometric.py       train a TEVP or Giesekus model
  evaluate_rheometric.py    evaluate it on a test protocol
  train_flow2d.py           train a 2D flow model
  predict_flow2d.py         predict the test simulations of a 2D model
configs/                    one YAML file per trained model (rheometric/, flow2d/)
experiments/                code specific to individual SI studies (baselines, extra data generation)
figures/, tables/           one script per figure / table of the paper
results/                    the figures and the numbers they show, as produced by those scripts
data/splits/                training / test membership of every 2D model
tools/                      Zenodo download; conversion of the original checkpoints to the release format
```

`data/<dataset>/`, `checkpoints/` and `predictions/` are not in git; they are downloaded from Zenodo (below).

## Installation

Python 3.11 with the versions used for the paper:

```bash
pip install -r requirements.txt
```

JAX is only used to generate the rheometric data; the CPU build is sufficient. Training was done on one NVIDIA GPU
(H200, A100 or V100); evaluation and all figure scripts also run on a CPU.

## Data and trained models

The simulation data (COMSOL Multiphysics), all trained models in this repository's checkpoint format, and the model
predictions used by the figure scripts are archived on Zenodo: **DOI: [10.5281/zenodo.24961262](https://doi.org/10.5281/zenodo.24961262)**. Download and unpack them into the
repository root with

```bash
bash tools/download_zenodo.sh                         # data/, checkpoints/, predictions/ (~5.4 GB); verifies checksums
```

[`data/README.md`](data/README.md) describes the simulation files, the Weissenberg-number conventions and the
train/test splits.

The rheometric data are not stored: they are generated exactly from fixed random seeds by `rheoformer/rheometric.py`.

## Quick start

```bash
# Rheometric flows: train the TEVP model (N_train = 1000) and test it in startup of steady shear
python scripts/train_rheometric.py --config configs/rheometric/tevp.yaml --out runs/tevp_N1000
python scripts/evaluate_rheometric.py --checkpoint runs/tevp_N1000/model.pt --protocol startup_shear --out runs/tevp_N1000/startup.npz

# Canonical flows: train the Oldroyd-B contraction model on 64 simulations and predict its test set
python scripts/train_flow2d.py --config configs/flow2d/contraction_oldroydb_N64.yaml --out runs/contraction_oldroydb_N64
python scripts/predict_flow2d.py --checkpoint runs/contraction_oldroydb_N64/model.pt --out runs/contraction_oldroydb_N64/test.npz
```

## Model summary

| | rheometric flows | canonical flows |
|---|---|---|
| input | deformation-rate history and time, `[t, c_in]` | first `tw` snapshots of (u_x, u_y, σ_xx, σ_yy, σ_xy) and node coordinates |
| encoder | linear embedding + 4 Fourier-type attention layers | temporal convolution + 8 Galerkin-type attention layers |
| decoder | cross-attention from query times + residual MLP | cross-attention from mesh nodes + latent time-marching propagator |
| output | stress (and structure parameter) history | all fields at the remaining snapshots |
| loss | relative L2, Eq. (5) | relative L2, Eq. (5) |

All fields are standardized channel-wise with the training-set mean and standard deviation; reported errors are in
physical units.

## License

Code: MIT License ([`LICENSE`](LICENSE)); the model code is adapted from OFormer (MIT). Data and trained models on
Zenodo: CC BY 4.0.

## Citation

If you use this code, please cite the paper (https://arxiv.org/abs/2510.01365).
