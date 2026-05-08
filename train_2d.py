"""
Training script for RheOFormer: neural operator for 2D viscoelastic flow.

Architecture
------------
  Encoder : IrregSTEncoder2D
            Embeds a spatiotemporal input window into a latent node field.
  Decoder : IrregSTDecoder2D
            Autoregressively rolls out future states from the latent.

Input fields  (tw time steps, n mesh nodes)
  [v_x, v_y, σ_xx, σ_yy, σ_xy, pos_x, pos_y]  →  shape [b, tw, n, 7]

Output fields (T - tw time steps)
  [v_x, v_y, σ_xx, σ_yy, σ_xy]                  →  shape [b, T-tw, n, 5]

Usage
-----
  python train_2d.py --config configs/2d_triangle.yaml
  python train_2d.py --config configs/2d_channel.yaml

Data
----
  Data are stored as .npz files; see dataset.py for the expected layout.
  A separate config file controls all geometry-specific parameters so the
  same script works for any case (triangle obstacle, contraction channel, …).
"""

import os
import logging
import argparse

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from model import IrregSTEncoder2D, IrregSTDecoder2D
from data.viscoelastic_2d_data import FlowDataset
from utils.canonical_utils import load_checkpoint, save_checkpoint, ensure_dir, rel_loss, normalise_fields, denormalise_fields, make_image_grid, load_config


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(cfg):
    """Instantiate encoder and decoder from config."""
    encoder = IrregSTEncoder2D(
        input_channels=cfg.in_channels,  
        time_window=cfg.tw,
        in_emb_dim=cfg.emb_dim,
        out_chanels=cfg.emb_dim,
        heads=cfg.attention_heads,
        depth=cfg.depth,
        res=cfg.res,
        use_ln=True,
        emb_dropout=cfg.emb_dropout,
    )
    decoder = IrregSTDecoder2D(
        latent_channels=cfg.emb_dim,
        out_channels=cfg.out_channels, 
        res=cfg.res,
        scale=2,
        dropout=cfg.dropout,
    )
    n_params = (
        sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        + sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    )
    print(f'Total trainable parameters: {n_params:,}')
    return encoder, decoder


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(encoder, decoder, test_loader, train_stats, device,
             n_iter, sample_dir, cfg):
    """Evaluate on the full test set and save visualisation images.

    Test data is loaded without normalisation; training statistics are
    applied here so the model always receives normalised inputs.

    Returns:
        (mean_loss)
    """
    encoder.eval()
    decoder.eval()

    batch_losses = []
    vis_gt, vis_pred, vis_coords = [], [], []
    n_vis = 0

    for x, y, pos in tqdm(test_loader, desc='  eval', leave=False):
        x, y, pos = x.to(device), y.to(device), pos.to(device)
        x, y = normalise_fields(x, y, train_stats)

        z    = encoder(x, pos)
        pred = decoder(z, pos, y.shape[1], pos)

        batch_losses.append(rel_loss(pred, y).item())

        if n_vis < 8:
            n = min(8 - n_vis, y.shape[0])
            vis_gt.append(y[:n, -1:])
            vis_pred.append(pred[:n, -1:])
            vis_coords.append(pos[:n])
            n_vis += n

    gt     = torch.cat(vis_gt,     dim=0)  # [≤8, 1, nodes, 5]
    pr     = torch.cat(vis_pred,   dim=0)
    coords = torch.cat(vis_coords, dim=0)

    gt, pr = denormalise_fields(gt, pr, train_stats)
    
    channel_names = ['Vx', 'Vy', 'Sxx', 'Syy', 'Sxy']
    for ch, name in enumerate(channel_names):
        make_image_grid(
            gt[cfg.test_sample_num, :, :, ch], pr[cfg.test_sample_num, :, :, ch], coords[0],
            os.path.join(sample_dir, f'{name}_iter{n_iter}.png'),
            error_cap=cfg.error_cap,
            mesh_mask=cfg.mesh_mask,
        )

    return float(np.mean(batch_losses))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Train RheOFormer on 2D viscoelastic flow')
    parser.add_argument('--config', required=True,
                        help='Path to YAML config file '
                             '(e.g. configs/2d_triangle.yaml)')
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Reproducibility
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    torch.multiprocessing.set_sharing_strategy('file_system')
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # ----- datasets & loaders -----
    print('Loading datasets...')
    train_set = FlowDataset(cfg.train_data, interval=cfg.interval,
                            tw=cfg.tw, use_normalized=True)
    test_set  = FlowDataset(cfg.test_data,  interval=cfg.interval,
                            tw=cfg.tw, use_normalized=False)

    loader_kw    = dict(num_workers=cfg.num_workers,
                        pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size,
                              shuffle=True,  **loader_kw)
    test_loader  = DataLoader(test_set,  batch_size=cfg.batch_size,
                              shuffle=False, **loader_kw)

    # ----- model -----
    print('Building model...')
    encoder, decoder = build_model(cfg)
    encoder = encoder.to(device)
    decoder = decoder.to(device)

    # ----- output directories & logging -----
    checkpoint_dir = os.path.join(cfg.log_dir, 'checkpoints')
    sample_dir     = os.path.join(cfg.log_dir, 'Figures')
    ensure_dir(checkpoint_dir)
    ensure_dir(sample_dir)

    writer = SummaryWriter(
        log_dir=os.path.join(cfg.log_dir, 'RunSummary'), write_to_disk=True)

    logging.basicConfig(
        filename=os.path.join(cfg.log_dir, 'train.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )
    logger = logging.getLogger(__name__)
    logger.info(f'Config: {vars(cfg)}')

    # ----- optimiser & scheduler -----
    all_params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer  = torch.optim.AdamW(all_params, lr=cfg.lr,
                                   weight_decay=cfg.weight_decay)
    scheduler  = OneCycleLR(optimizer, max_lr=cfg.lr,
                            total_steps=cfg.iters,
                            div_factor=1e4, pct_start=0.3,
                            final_div_factor=1e6)

    # ----- optional checkpoint resumption -----
    start_iter = 0
    if cfg.resume:
        ckpt_path = cfg.ckpt_path if cfg.ckpt_path else checkpoint_dir
        print(f'Resuming from: {ckpt_path}')
        ckpt = load_checkpoint(ckpt_path)
        encoder.load_state_dict(ckpt['encoder'])
        decoder.load_state_dict(ckpt['decoder'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_iter = ckpt['n_iter']
        print(f'Resumed at iteration {start_iter}')

    # ----- training loop -----
    n_iter = start_iter
    n_out_steps  = cfg.curriculum_init
    train_losses = []
    test_losses  = []

    with tqdm(total=cfg.iters, initial=n_iter) as pbar:
        data_iter = iter(train_loader)

        while n_iter < cfg.iters:
            encoder.train()
            decoder.train()

            try:
                x, y, pos = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x, y, pos = next(data_iter)

            x, y, pos = x.to(device), y.to(device), pos.to(device)

            # Forward pass with curriculum shortening of the output window
            z = encoder(x, pos)
            if n_iter < int(cfg.curriculum_ratio * cfg.iters):
                progress = (n_iter * 2) / (cfg.iters * cfg.curriculum_ratio)
                increment = int(
                    max(0.0, progress - 1.0)
                    * ((y.shape[1] - n_out_steps) / 2.0)
                ) * 2
                n_out_steps = min(n_out_steps + increment, y.shape[1])
                y_train = y[:, :n_out_steps]
                pred    = decoder(z, pos, n_out_steps, pos)
            else:
                y_train = y
                pred    = decoder(z, pos, y.shape[1], pos)

            loss = rel_loss(pred, y_train)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            train_losses.append(loss.item())
            writer.add_scalar('train/loss', loss.item(), n_iter)

            pbar.set_description(
                f'loss {loss.item()*1e4:.1f}e-4 | '
                f'lr {optimizer.param_groups[0]["lr"]:.1e} | '
                f'out_steps {y_train.shape[1]}'
            )
            pbar.update(1)
            n_iter += 1

            # ----- periodic evaluation & checkpoint -----
            if n_iter % cfg.ckpt_every == 0 or n_iter >= cfg.iters:
                t_loss = evaluate(
                    encoder, decoder, test_loader,
                    train_set.statistics, device, n_iter, sample_dir, cfg,
                )
                test_losses.append(t_loss)

                writer.add_scalar('test/loss', t_loss, n_iter)
                log_msg = (f'iter {n_iter} | '
                           f'train_loss {train_losses[-1]*1e4:.2f}e-4 | '
                           f'test_loss {t_loss*1e4:.2f}e-4')
                print(f'\niter {n_iter:>6d} | test_loss {t_loss*1e4:.2f}e-4')

                logger.info(log_msg)

                ckpt = {
                    'encoder':   encoder.state_dict(),
                    'decoder':   decoder.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'n_iter':    n_iter,
                }
                save_checkpoint(
                    ckpt,
                    os.path.join(checkpoint_dir,
                                 f'checkpoint_{n_iter}.ckpt'),
                )

    writer.close()

    # Save training and test loss curves
    for losses, fname, log_scale in [
        (train_losses, 'train_loss.png', True),
        (test_losses,  'test_loss.png',  False),
    ]:
        plt.figure()
        plt.plot(losses)
        if log_scale:
            plt.yscale('log')
        plt.xlabel('Checkpoint index')
        plt.ylabel('Relative L2 loss')
        plt.tight_layout()
        plt.savefig(os.path.join(cfg.log_dir, fname), dpi=150)
        plt.close()


if __name__ == '__main__':
    main()
