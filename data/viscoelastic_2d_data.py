"""
Geometry-agnostic dataset class for 2D viscoelastic flow simulations.

Each simulation is stored as a single .npz file with the following arrays:

    pos       : [T, n, 2]  mesh node coordinates (constant in time)
    vel       : [T, n, 2]  velocity   (v_x, v_y)
    Sigma_xx  : [T, n]     normal stress  σ_xx
    Sigma_yy  : [T, n]     normal stress  σ_yy
    Sigma_xy  : [T, n]     shear stress   σ_xy

where T is the number of snapshots and n is the number of mesh nodes.

The dataset stacks the first `tw` time steps into context window x and
the remaining steps into prediction target y:

    x : [tw,   n, 7]   (v_x, v_y, σ_xx, σ_yy, σ_xy, pos_x, pos_y)
    y : [T-tw, n, 5]   (v_x, v_y, σ_xx, σ_yy, σ_xy)

When ``use_normalized=True`` both x and y are z-score normalised using
statistics computed over the full dataset (training split).
When ``use_normalized=False`` (test / evaluation), raw values are returned
so the caller can apply training statistics explicitly.
"""

import glob
import argparse

import numpy as np
from torch.utils.data import Dataset


class FlowDataset(Dataset):
    """Viscoelastic flow — spatiotemporal dataset (geometry-agnostic).

    Args:
        data_path      : Directory containing *.npz simulation files.
        interval       : Temporal sub-sampling stride (default: 2).
        tw             : Number of input (context) time steps (default: 5).
        use_normalized : If True, normalise velocity and stress fields with
                         dataset-wide z-score statistics.
    """

    def __init__(
        self,
        data_path: str,
        interval: int = 2,
        tw: int = 5,
        use_normalized: bool = True,
    ):
        self.data_path      = data_path
        self.interval       = interval
        self.tw             = tw
        self.use_normalized = use_normalized

        self.fname_lst = sorted(glob.glob(data_path + '/*.npz'))
        if not self.fname_lst:
            raise FileNotFoundError(
                f'No .npz files found in: {data_path}')

        self.cache: dict      = {}
        self.statistics: dict = {}
        self._prepare_data()

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.fname_lst)

    def __getitem__(self, idx):
        """Return (x, y, pos) for simulation ``idx``.

        x   : float32 [tw,   n, 7]  normalised input window
        y   : float32 [T-tw, n, 5]  target fields
        pos : float32 [n,    2]     mesh node coordinates (raw)
        """
        return self.cache[idx]

    def get_statistics(self) -> dict:
        """Return the per-field normalisation statistics dict."""
        return self.statistics

    # ------------------------------------------------------------------
    def _prepare_data(self):
        """Load all simulations, compute global statistics, build cache."""
        sxx_all, syy_all, sxy_all, vel_all, pos_all = [], [], [], [], []

        for fname in self.fname_lst:
            data = np.load(fname)
            s    = slice(None, None, self.interval)  # temporal sub-sampling
            
            if data['pos'].ndim == 3:
                pos_seq = data['pos'][s].astype(np.float32)
                pos_all.append(pos_seq[0:1])
            else:
                pos_seq = data['pos'].astype(np.float32)
                pos_all.append(pos_seq[None, ...])

            if data['Sigma_xx'].ndim == 3:
                sxx_all.append(data['Sigma_xx'][None, s].astype(np.float32))
                syy_all.append(data['Sigma_yy'][None, s].astype(np.float32))
                sxy_all.append(data['Sigma_xy'][None, s].astype(np.float32))
            else:
                sxx_all.append(data['Sigma_xx'][None, s, :, None].astype(np.float32))
                syy_all.append(data['Sigma_yy'][None, s, :, None].astype(np.float32))
                sxy_all.append(data['Sigma_xy'][None, s, :, None].astype(np.float32))
                
            vel_all.append(data['vel'][None,      s].astype(np.float32))
            del data

        sxx_all = np.concatenate(sxx_all, axis=0)   # [N, T, n, 1]
        syy_all = np.concatenate(syy_all, axis=0)   # [N, T, n, 1]
        sxy_all = np.concatenate(sxy_all, axis=0)   # [N, T, n, 1]
        vel_all = np.concatenate(vel_all, axis=0)   # [N, T, n, 2]
        pos_all = np.concatenate(pos_all, axis=0)   # [N, n, 2]

        n_files = len(self.fname_lst)
        print(f'Loaded {n_files} simulations | '
              f'stress shape: {sxx_all.shape} | '
              f'velocity shape: {vel_all.shape} | '
              f'position shape: {pos_all.shape}')

        # Global z-score statistics (computed over all files in this split)
        self.statistics = {
            'vel_x_mean': float(np.mean(vel_all[..., 0])),
            'vel_x_std':  float(np.std( vel_all[..., 0])),
            'vel_y_mean': float(np.mean(vel_all[..., 1])),
            'vel_y_std':  float(np.std( vel_all[..., 1])),
            'sxx_mean':   float(np.mean(sxx_all)),
            'sxx_std':    float(np.std( sxx_all)),
            'syy_mean':   float(np.mean(syy_all)),
            'syy_std':    float(np.std( syy_all)),
            'sxy_mean':   float(np.mean(sxy_all)),
            'sxy_std':    float(np.std( sxy_all)),
            'pos_x_min':  float(np.min( pos_all[..., 0])),
            'pos_x_max':  float(np.max( pos_all[..., 0])),
            'pos_y_min':  float(np.min( pos_all[..., 1])),
            'pos_y_max':  float(np.max( pos_all[..., 1])),
        }
        self.statistics['x_len'] = (self.statistics['pos_x_max']
                                    - self.statistics['pos_x_min'])
        self.statistics['y_len'] = (self.statistics['pos_y_max']
                                    - self.statistics['pos_y_min'])

        for k, v in self.statistics.items():
            print(f'  {k}: {v:.6g}')

        # Build per-simulation cache
        for seq_no in range(n_files):
            sxx = sxx_all[seq_no]   # [T, n]
            syy = syy_all[seq_no]
            sxy = sxy_all[seq_no]
            vel = vel_all[seq_no]   # [T, n, 2]
            pos = pos_all[seq_no]   # [n, 2]

            if self.use_normalized:
                sxx = (sxx - self.statistics['sxx_mean']) / self.statistics['sxx_std']
                syy = (syy - self.statistics['syy_mean']) / self.statistics['syy_std']
                sxy = (sxy - self.statistics['sxy_mean']) / self.statistics['sxy_std']
                vel = np.concatenate([
                    ((vel[..., 0] - self.statistics['vel_x_mean'])
                     / self.statistics['vel_x_std'])[..., None],
                    ((vel[..., 1] - self.statistics['vel_y_mean'])
                     / self.statistics['vel_y_std'])[..., None],
                ], axis=-1)

            # x : [tw, n, 7]  — input context window
            pos_tiled = pos[None].repeat(self.tw, axis=0)  # [tw, n, 2]
            x = np.concatenate(
                [vel[:self.tw], sxx[:self.tw], syy[:self.tw],
                 sxy[:self.tw], pos_tiled], axis=2
            ).astype(np.float32)

            # y : [T-tw, n, 5]  — prediction target
            y = np.concatenate(
                [vel[self.tw:], sxx[self.tw:],
                 syy[self.tw:], sxy[self.tw:]], axis=2
            ).astype(np.float32)

            self.cache[seq_no] = (x, y, pos)


# ---------------------------------------------------------------------------
# Utility: compute and dump training statistics to disk
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Compute and save dataset statistics for a training split')
    parser.add_argument('data_path', type=str,
                        help='Directory containing training *.npz files')
    parser.add_argument('--out', type=str, default='train_statistics.npz',
                        help='Output .npz file path (default: train_statistics.npz)')
    args = parser.parse_args()

    dataset = FlowDataset(args.data_path, use_normalized=False)
    np.savez(args.out, **dataset.get_statistics())
    print(f'Statistics saved to: {args.out}')
