"""Utility functions: checkpoint I/O and directory helpers."""

import os
import shutil
import types
import torch
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from mpl_toolkits.axes_grid1 import ImageGrid
from matplotlib.ticker import FormatStrFormatter

# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(state, save_path: str, is_best: bool = False,
                    max_keep: int = None):
    """Save a model checkpoint and optionally keep only the N most recent.

    Args:
        state     : Dict returned by model.state_dict() plus metadata.
        save_path : Full path of the checkpoint file to write.
        is_best   : If True, also copy to ``<dir>/best_model.ckpt``.
        max_keep  : If set, delete older checkpoints beyond this count.
    """
    torch.save(state, save_path)

    save_dir  = os.path.dirname(save_path)
    list_path = os.path.join(save_dir, 'latest_checkpoint.txt')
    entry     = os.path.basename(save_path) + '\n'

    if os.path.exists(list_path):
        with open(list_path) as f:
            ckpt_list = [entry] + f.readlines()
    else:
        ckpt_list = [entry]

    if max_keep is not None:
        for old in ckpt_list[max_keep:]:
            old_path = os.path.join(save_dir, old.strip())
            if os.path.exists(old_path):
                os.remove(old_path)
        ckpt_list = ckpt_list[:max_keep]

    with open(list_path, 'w') as f:
        f.writelines(ckpt_list)

    if is_best:
        shutil.copyfile(save_path,
                        os.path.join(save_dir, 'best_model.ckpt'))


def load_checkpoint(ckpt_dir_or_file: str, map_location=None,
                    load_best: bool = False):
    """Load a checkpoint from a file path or directory.

    If a directory is given, loads the entry listed in
    ``latest_checkpoint.txt`` (or ``best_model.ckpt`` when
    ``load_best=True``).

    Args:
        ckpt_dir_or_file : Path to a checkpoint file or directory.
        map_location     : Passed directly to ``torch.load``.
        load_best        : If True and a directory is given, loads
                           ``best_model.ckpt``.

    Returns:
        The loaded checkpoint dict.
    """
    if os.path.isdir(ckpt_dir_or_file):
        if load_best:
            ckpt_path = os.path.join(ckpt_dir_or_file, 'best_model.ckpt')
        else:
            list_path = os.path.join(ckpt_dir_or_file,
                                     'latest_checkpoint.txt')
            with open(list_path) as f:
                ckpt_path = os.path.join(ckpt_dir_or_file,
                                         f.readline().strip())
    else:
        ckpt_path = ckpt_dir_or_file

    ckpt = torch.load(ckpt_path, map_location=map_location)
    print(f'Loaded checkpoint: {ckpt_path}')
    return ckpt


def ensure_dir(dir_name: str):
    """Create directory (and parents) if it does not exist."""
    os.makedirs(dir_name, exist_ok=True)



# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> types.SimpleNamespace:
    """Load a YAML config file and return it as a SimpleNamespace.

    CLI key=value overrides (e.g. ``tw=10``) can be passed after --config;
    they are applied after the file is loaded.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return types.SimpleNamespace(**cfg)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def rel_loss(pred, target, p=2, size_average=False, time_average=False):
    """Relative Lp loss normalised by the ground-truth norm.

    Norms are computed jointly over the time and node dimensions so the
    loss reflects overall trajectory accuracy.

    Args:
        pred          : Tensor [b, t, n, c]  model predictions
        target        : Tensor [b, t, n, c]  ground truth
        p             : Norm order (default: L2)
        size_average  : If True, additionally divide by number of nodes.
        time_average  : If True, additionally divide by number of time steps.

    Returns:
        Scalar loss averaged over the batch.
    """
    eps = 1e-6
    diff_norms = (
        torch.norm(pred - target, p=p, dim=(1, 2))
        / (torch.norm(target, p=p, dim=(1, 2)) + eps)
    )  # [b, c]
    loss = diff_norms.sum() / pred.shape[0]
    if size_average:
        loss = loss / pred.shape[2]
    if time_average:
        loss = loss / pred.shape[1]
    return loss


def rmse_loss(pred, target):
    return torch.sqrt(nn.functional.mse_loss(pred, target))


# ---------------------------------------------------------------------------
# Data normalisation helper (used during evaluation)
# ---------------------------------------------------------------------------

def normalise_fields(x, y, stats):
    """Normalise velocity and stress fields using training-set statistics.

    Applied to test batches loaded without pre-normalisation.
    Mesh-coordinate channels (indices 5–6 of x) are left unchanged.

    Args:
        x     : Tensor [b, t, n, 7]  input  (vx, vy, σxx, σyy, σxy, px, py)
        y     : Tensor [b, t, n, 5]  target (vx, vy, σxx, σyy, σxy)
        stats : dict   training-set statistics from FlowDataset.get_statistics()

    Returns:
        (x, y) with physical fields normalised in-place.
    """
    field_stats = [
        ('vel_x_mean', 'vel_x_std'),
        ('vel_y_mean', 'vel_y_std'),
        ('sxx_mean',   'sxx_std'),
        ('syy_mean',   'syy_std'),
        ('sxy_mean',   'sxy_std'),
    ]
    for ch, (mean_k, std_k) in enumerate(field_stats):
        x[..., ch] = (x[..., ch] - stats[mean_k]) / stats[std_k]
        y[..., ch] = (y[..., ch] - stats[mean_k]) / stats[std_k]
    return x, y

def denormalise_fields(x, y, stats):
    field_stats = [
        ('vel_x_mean', 'vel_x_std'),
        ('vel_y_mean', 'vel_y_std'),
        ('sxx_mean',   'sxx_std'),
        ('syy_mean',   'syy_std'),
        ('sxy_mean',   'sxy_std'),
    ]
    for ch, (mean_k, std_k) in enumerate(field_stats):
        x[..., ch] = x[..., ch] * stats[std_k] + stats[mean_k]
        y[..., ch] = y[..., ch] * stats[std_k] + stats[mean_k]
    return x, y

# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

# Maps the mesh_mask config string to a boolean mask over triangulation cells.
# Each lambda receives centroid arrays (cx, cy) and returns a bool array.
MESH_MASKS = {
    'triangle_obstacle': lambda cx, cy: (cx > -3) & (cy < 0.1) & (cy > cx + 2.9),
    'contraction_channel': lambda cx, cy: (cx > 0) & (cy > 1),
    'none':              lambda cx, cy: np.zeros(len(cx), dtype=bool),
}


def make_image_grid(gt, pred, pos, out_path, error_cap, mesh_mask):
    """Save a three-row comparison figure for a single field channel.

    Rows: ground truth | prediction | point-wise relative error.

    Args:
        gt        : Tensor [t, n]  ground-truth sequence (last frame is plotted)
        pred      : Tensor [t, n]  predicted sequence     (last frame is plotted)
        pos       : Tensor [n, 2]  mesh node (x, y) coordinates
        out_path  : str  output file path (.png)
        error_cap : float  colour-scale upper bound for the relative-error panel
        mesh_mask : str  key into MESH_MASKS (e.g. 'triangle_obstacle' or 'contraction_channel' or 'none')
    """
    gt_np   = gt[-1].detach().cpu().numpy()    # [n]
    pred_np = pred[-1].detach().cpu().numpy()  # [n]
    pos_np  = pos.detach().cpu().numpy()       # [n, 2]

    rel_err = np.abs((gt_np - pred_np) / (np.abs(gt_np) + 1e-8))

    x_c, y_c = pos_np[:, 0], pos_np[:, 1]
    triang    = tri.Triangulation(x_c, y_c)

    cx = np.mean(x_c[triang.triangles], axis=1)
    cy = np.mean(y_c[triang.triangles], axis=1)
    mask_fn = MESH_MASKS.get(mesh_mask, MESH_MASKS['none'])
    triang.set_mask(mask_fn(cx, cy))

    vmin, vmax = gt_np.min(), gt_np.max()
    rows   = [gt_np,  pred_np, rel_err]
    labels = ['Ground Truth', 'Prediction', 'Relative Error']
    vmins  = [vmin, vmin, 0.0]
    vmaxs  = [vmax, vmax, error_cap]

    fig  = plt.figure(figsize=(12, 6))
    grid = ImageGrid(fig, 111, nrows_ncols=(3, 1),
                     cbar_mode='each', cbar_location='right',
                     cbar_size='2%', cbar_pad=0.1)

    for ax, cax, data, label, vlo, vhi in zip(
            grid, grid.cbar_axes, rows, labels, vmins, vmaxs):
        tpc  = ax.tripcolor(triang, data, shading='gouraud',
                            cmap='jet', vmin=vlo, vmax=vhi)
        cbar = cax.colorbar(tpc)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        cbar.set_label(label, fontsize=10)

    plt.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.close()

