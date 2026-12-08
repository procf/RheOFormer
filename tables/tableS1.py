"""Table S1: physical consistency of the canonical-flow predictions (flux, divergence, wall slip).

Rows: Oldroyd-B contraction (model contraction_oldroydb_N64, 16 test simulations), Giesekus contraction
(contraction_giesekus, 4) and the triangular obstacle (wake_fig5, the Fig. 5 model, 24). The obstacle row
is computed from the wake prediction file (--wake); it is skipped with a message if that file is absent.
All quantities are in physical units, over every predicted frame of every test simulation: per-frame values
are averaged over frames, then mean and standard deviation (population) over simulations are reported.

Geometry: contraction half channel x in [-10, 10] cm, y in [0, 4] (y = 0 symmetry line, downstream
half-width 1, solid corner x > 0, y > 1); obstacle domain x in [-4, 0], y in [-1, 1], obstacle = triangle
(-3, -0.1), (-3, 0.1), (-2.8, 0.1), inlet x = -4.
- Mesh operator: Delaunay triangulation of the nodes, without triangles whose centroid lies in the solid
  and without degenerate triangles; gradients are piecewise linear (P1) per triangle.
- Flux deviation (contraction only; the obstacle channel has open lateral boundaries):
  Q(x) = int_0^h u_x dy along a cross-section (linear interpolation, 801 points, trapezoidal rule),
  at x = -7.5, -5, -2.5 (h = 4) and x = +2.5, +5 (h = 1); |Q - Q_in| / Q_in with Q_in the reference
  flux at the inlet x = -10 in the same frame, averaged over the five sections. The same quantity for the
  reference data (interpolation floor) is reported in parentheses.
- Divergence: ||div u_pred - div u_ref|| / ||grad u_ref||, area-weighted L2 over the fluid triangles,
  same operator for both fields.
- Wall slip: RMS |u_pred| over the no-slip wall nodes / U_ref. The model input has no boundary
  indicator, so wall nodes are those where the reference |u| is 0 in every predicted frame (444 contraction
  nodes, 16 obstacle nodes; all on the geometric walls). U_ref = Q_in / 1 (mean downstream velocity) for
  the contraction and the mean reference u_x over the interior inlet nodes (x = -4) for the obstacle.

Inputs : predictions/flow2d/contraction_oldroydb_N64.npz, contraction_giesekus.npz, wake_fig5.npz
Outputs: results/numbers/tableS1.csv (table as printed), results/numbers/tableS1.json (per-section flux,
         per-simulation values)
"""

import argparse
import csv
import json
import os

import matplotlib.tri as mtri
import numpy as np

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PRED = os.path.join(REPO, "predictions", "flow2d")
SECTIONS = ((-7.5, 4.0), (-5.0, 4.0), (-2.5, 4.0), (2.5, 1.0), (5.0, 1.0))   # (x, channel half-height)


def solid_contraction(cx, cy):
    return (cx > 0) & (cy > 1)


def solid_obstacle(cx, cy):
    return (cx > -3) & (cy < 0.1) & (cy > cx + 2.9)


def fluid_mesh(pos, solid):
    """Triangulation with solid/degenerate triangles masked; also the kept triangles and their signed areas."""
    x, y = pos[:, 0], pos[:, 1]
    tri = mtri.Triangulation(x, y)
    t = tri.triangles
    area = 0.5 * ((x[t[:, 1]] - x[t[:, 0]]) * (y[t[:, 2]] - y[t[:, 0]]) - (x[t[:, 2]] - x[t[:, 0]]) * (y[t[:, 1]] - y[t[:, 0]]))
    keep = ~solid(x[t].mean(axis=1), y[t].mean(axis=1)) & (np.abs(area) > 1e-12)
    tri.set_mask(~keep)
    return tri, t[keep], area[keep]


def p1_gradient(f, pos, t, area):
    """Gradient of the piecewise-linear interpolant per triangle: f [..., nodes] -> (df/dx, df/dy) [..., triangles]."""
    x, y = pos[:, 0], pos[:, 1]
    i, j, k = t[:, 0], t[:, 1], t[:, 2]
    b = np.stack([y[j] - y[k], y[k] - y[i], y[i] - y[j]], axis=1)
    c = np.stack([x[k] - x[j], x[i] - x[k], x[j] - x[i]], axis=1)
    ft = f[..., t]
    return (ft * b).sum(-1) / (2 * area), (ft * c).sum(-1) / (2 * area)


def divergence_error(pred, gt, pos, t, area):
    """||div u_pred - div u_gt|| / ||grad u_gt|| per simulation (frame-averaged); fields [s, f, n, >=2]."""
    (pxx, _), (_, pyy) = (p1_gradient(pred[..., c], pos, t, area) for c in (0, 1))
    (gxx, gxy), (gyx, gyy) = (p1_gradient(gt[..., c], pos, t, area) for c in (0, 1))
    w = np.abs(area)
    num = (((pxx + pyy) - (gxx + gyy)) ** 2 * w).sum(-1)
    den = ((gxx ** 2 + gxy ** 2 + gyx ** 2 + gyy ** 2) * w).sum(-1)
    return np.sqrt(num / den).mean(axis=1)


def section_flux(tri, ux, x0, h, ny=801):
    """Q = int_0^h u_x dy along x = x0, per simulation and frame; ux [s, f, n]."""
    ys = np.linspace(0, h, ny)
    xs = np.full_like(ys, x0)
    q = np.empty(ux.shape[:2])
    for s in range(ux.shape[0]):
        for f in range(ux.shape[1]):
            v = mtri.LinearTriInterpolator(tri, ux[s, f])(xs, ys)
            if np.ma.is_masked(v):
                raise RuntimeError(f"section x = {x0} leaves the mesh")
            q[s, f] = np.trapz(np.asarray(v), ys)
    return q


def wall_slip(pred, gt, u_ref):
    """RMS predicted |u| on the no-slip nodes (reference |u| = 0 in every frame) / u_ref [s, f]; per simulation."""
    wall = np.abs(gt[..., :2]).max(axis=(0, 1, 3)) < 1e-10
    speed = np.linalg.norm(pred[..., wall, :2], axis=-1)
    return (np.sqrt((speed ** 2).mean(-1)) / u_ref).mean(axis=1), int(wall.sum())


def load(path):
    with np.load(path) as d:
        return d["pred"].astype(np.float64), d["gt"].astype(np.float64), d["pos"].astype(np.float64)


def contraction_row(path):
    pred, gt, pos = load(path)
    tri, t, area = fluid_mesh(pos, solid_contraction)
    q_in = section_flux(tri, gt[..., 0], -10 + 1e-9, 4.0)          # reference inlet flux of the half channel
    flux = {"pred": [], "gt": []}
    for x0, h in SECTIONS:
        for src, arr in (("pred", pred), ("gt", gt)):
            flux[src].append((np.abs(section_flux(tri, arr[..., 0], x0, h) - q_in) / q_in).mean(axis=1))
    slip, n_wall = wall_slip(pred, gt, q_in / 1.0)
    return {"n_test": len(gt), "n_wall_nodes": n_wall,
            "flux_pred": np.mean(flux["pred"], axis=0), "flux_gt": np.mean(flux["gt"], axis=0),
            "flux_per_section": {f"x={x0:+.1f}": {src: float(np.mean(flux[src][i])) for src in flux}
                                 for i, (x0, _) in enumerate(SECTIONS)},
            "divergence": divergence_error(pred, gt, pos, t, area), "wall_slip": slip}


def obstacle_row(path):
    pred, gt, pos = load(path)
    _, t, area = fluid_mesh(pos, solid_obstacle)
    inlet = np.isclose(pos[:, 0], -4) & ~np.isclose(np.abs(pos[:, 1]), 1)
    slip, n_wall = wall_slip(pred, gt, gt[..., inlet, 0].mean(-1))
    return {"n_test": len(gt), "n_wall_nodes": n_wall,
            "divergence": divergence_error(pred, gt, pos, t, area), "wall_slip": slip}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oldroydb", default=os.path.join(PRED, "contraction_oldroydb_N64.npz"))
    parser.add_argument("--giesekus", default=os.path.join(PRED, "contraction_giesekus.npz"))
    parser.add_argument("--wake", default=os.path.join(PRED, "wake_fig5.npz"))
    parser.add_argument("--out", default=os.path.join(REPO, "results", "numbers"))
    args = parser.parse_args()

    rows = {"Oldroyd-B contraction": contraction_row(args.oldroydb),
            "Giesekus contraction": contraction_row(args.giesekus)}
    if os.path.exists(args.wake):
        rows["Triangular obstacle"] = obstacle_row(args.wake)
    else:
        print(f"{args.wake} not found: obstacle row skipped")

    os.makedirs(args.out, exist_ok=True)
    table, details = [], {}
    for case, r in rows.items():
        flux = (f"{100 * r['flux_pred'].mean():.2f}% ({100 * r['flux_gt'].mean():.2f}%)" if "flux_pred" in r else "-")
        table.append([f"{case} (Ntest = {r['n_test']})", flux,
                      f"{r['divergence'].mean():.3f}±{r['divergence'].std():.3f}",
                      f"{r['wall_slip'].mean():.4f}±{r['wall_slip'].std():.4f}"])
        details[case] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
        print(" | ".join(table[-1]))
    with open(os.path.join(args.out, "tableS1.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "flux deviation (reference)", "divergence", "wall slip"])
        w.writerows(table)
    with open(os.path.join(args.out, "tableS1.json"), "w") as f:
        json.dump(details, f, indent=1)


if __name__ == "__main__":
    main()
