# 2D simulation data

The canonical-flow simulations used to train and test every 2D model of the paper (COMSOL Multiphysics 6.1; setups in
SI Section A). The simulation files are distributed on Zenodo (DOI: [10.5281/zenodo.24961262](https://doi.org/10.5281/zenodo.24961262)); `splits/` and `MANIFEST.csv`
are in this repository.

```
data/
  MANIFEST.csv              file, case, Wi, u_in, sha256 of every simulation file
  splits/<model>.json       training / test membership of each 2D model (paths relative to data/)
  contraction_oldroydb/     80 files  ob_contraction_Wi<Wi>.npz        Oldroyd-B, 4:1 planar contraction
  contraction_giesekus/     28 files  giesekus_contraction_Wi<Wi>.npz  Giesekus, 4:1 planar contraction
  wake_oldroydb/           224 files  ob_wake_Wi<Wi>.npz              Oldroyd-B wake behind a triangle:
                                                                     200 simulations on a Wi grid from 0.1 to 1.0
                                                                     and 24 held-out test simulations
```

`<Wi>` is the Weissenberg number of the paper with five decimals. The files are the original simulation exports,
unmodified (3.2 GB in total; `MANIFEST.csv` gives their SHA-256).

## File format

Each file is an uncompressed NumPy `.npz` with float64 arrays over T stored snapshots and N mesh nodes:

| key | shape | content |
|---|---|---|
| `pos` | [T, N, 2] | node coordinates in cm (contraction x ∈ [−10, 10], y ∈ [0, 4]; wake x ∈ [−4, 0], y ∈ [−1, 1]), identical at every snapshot |
| `vel` | [T, N, 2] | velocity u_x, u_y in m/s (the figures show cm/s) |
| `Sigma_xx`, `Sigma_yy`, `Sigma_xy` | [T, N, 1] | polymer stress components |

| case | T | N | snapshots used (every 2nd) | input / predicted |
|---|---|---|---|---|
| Oldroyd-B contraction | 51 | 5425 | 26 | 10 / 16 |
| Giesekus contraction | 81 | 5424 | 41 | 10 / 31 |
| wake | 101 | 833 | 51 | 5 / 46 |

The Oldroyd-B contraction files contain extra keys from the export (`p`, `u_in`, `Re`, `Wi`); they are not used by
the code.

## Weissenberg number

| case | Wi of the paper |
|---|---|
| Oldroyd-B contraction | 40 · `u_in` (inlet velocity in m/s; relaxation time 0.1 s). **The `Wi` key stored in these files is 10 · `u_in` and is not the Wi of the paper.** |
| Giesekus contraction | 400 · maximum inlet u_x (m/s) at the last snapshot (relaxation time 1 s) |
| wake | 50 · inlet velocity (m/s) at the last snapshot (Eq. S4 with L = 2 mm, relaxation time 0.1 s) |

The last snapshot is used because the inlet velocity is ramped up during the first second (Eqs. S1, S2).

## Notes

* **Fig. 6d.** The Wi = 0.25164 simulation is both in the training set and in the 39-simulation test set of
  `contraction_oldroydb_sparse` (as in the published figure). Its split file also lists, under
  `test_training_log`, the set whose test loss was logged during the original training; it overlaps the training set.
* The Oldroyd-B data-efficiency training sets are not nested (only N32 ⊂ N64); the wake sets are
  (N15 ⊂ N25 ⊂ N50 ⊂ N100 ⊂ N200; the N100 set has 98 simulations). The 24 wake test simulations are not on the
  training grid.
