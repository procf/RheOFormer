"""
RheOFormer training script for rheometric flows.

Trains the encoder-decoder model on TEVP or Giesekus constitutive model data
generated from Gaussian Random Field (GRF) shear rate inputs.

Usage:
    python train_1d.py --config configs/1d_tevp.yaml
    python train_1d.py --config configs/1d_giesekus.yaml
"""

import argparse
import time
import os

import numpy as np
import torch
import yaml
from jax import random
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from utils.rheometric_utils import central_diff, relative_loss, load_config, normalize, denormalize, compute_normalization_stats
from model import Encoder1D, PointWiseDecoder1D


# =============================================================================
# Model Builder
# =============================================================================

def build_model(
    input_channels: int,
    out_channels: int,
    in_emb_dim: int,
    out_seq_emb_dim: int,
    encoder_depth: int,
    decoder_depth: int,
    decoder_scale: float,
    res: int,
) -> tuple:
    """
    Construct the RheOFormer encoder-decoder pair.

    Returns:
        (encoder, decoder) tuple.
    """
    encoder = Encoder1D(
        input_channels=input_channels,
        in_emb_dim=in_emb_dim,
        out_seq_emb_dim=out_seq_emb_dim,
        depth=encoder_depth,
        res=res,
    )
    decoder = PointWiseDecoder1D(
        latent_channels=out_seq_emb_dim,
        out_channels=out_channels,
        decoding_depth=decoder_depth,
        scale=decoder_scale,
        res=res,
    )

    total_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad) + sum(
        p.numel() for p in decoder.parameters() if p.requires_grad
    )
    print(f"Total trainable parameters: {total_params:,}")
    return encoder, decoder


def main():
    parser = argparse.ArgumentParser(description="Train RheOFormer on rheometric flows")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Override checkpoint directory (defaults to <log_dir>/checkpoints from config)")
    parser.add_argument("--n_train", type=int, default=None, help="Override data.n_train from config")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Determine which constitutive model to use based on config
    model_name = os.path.splitext(os.path.basename(args.config))[0].removeprefix("1d_")  # 'tevp' or 'giesekus'

    data_cfg = cfg["data"]
    if args.n_train is not None:
        data_cfg["n_train"] = args.n_train
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    res = data_cfg["resolution"]
    tmax = data_cfg["tmax"]

    # Anchor outputs under cfg.log_dir so each experiment is self-contained.
    log_dir = cfg.get("log_dir", f"./{model_name}_Results")
    cfg["log_dir"] = log_dir   # ensure it is persisted in the saved checkpoint
    save_dir = args.save_dir if args.save_dir is not None else os.path.join(log_dir, "checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    args.save_dir = save_dir
    print(f"Log directory:        {log_dir}")
    print(f"Checkpoint directory: {save_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Model: {model_name}")
    print(f"Training samples: {data_cfg['n_train']}, Test samples: {data_cfg['n_test']}, Resolution: {res}")

    # ── Data generation ─────────────────────────────────────────────────────
    if model_name == "tevp":
        from data.tevp_data import generate_grf_data, DEFAULT_PARAMS, DEFAULT_GRF

        params = cfg.get("material", DEFAULT_PARAMS)
        grf = cfg.get("grf", DEFAULT_GRF)

        key_train = random.PRNGKey(data_cfg["seed_train"])
        inputs_train, outputs_train = generate_grf_data(
            key_train, data_cfg["n_train"], res, tmax, params, grf
        )
        key_test = random.PRNGKey(data_cfg["seed_test"])
        inputs_test, outputs_test = generate_grf_data(
            key_test, data_cfg["n_test"], res, tmax, params, grf
        )

        # Reshape: TEVP input is scalar γ̇ -> (N, res, 1)
        x_train = torch.tensor(inputs_train, dtype=torch.float32).reshape(-1, res, 1)
        y_train = torch.tensor(outputs_train, dtype=torch.float32).reshape(-1, res, 2)
        x_test = torch.tensor(inputs_test, dtype=torch.float32).reshape(-1, res, 1)
        y_test = torch.tensor(outputs_test, dtype=torch.float32).reshape(-1, res, 2)

    elif model_name == "giesekus":
        from data.giesekus_data import generate_grf_data, DEFAULT_PARAMS, DEFAULT_GRF

        params = cfg.get("material", DEFAULT_PARAMS)
        grf = cfg.get("grf", DEFAULT_GRF)

        key_train = random.PRNGKey(data_cfg["seed_train"])
        inputs_train, outputs_train = generate_grf_data(
            key_train, data_cfg["n_train"], res, tmax, params, grf
        )
        key_test = random.PRNGKey(data_cfg["seed_test"])
        inputs_test, outputs_test = generate_grf_data(
            key_test, data_cfg["n_test"], res, tmax, params, grf
        )

        n_train = data_cfg["n_train"]
        n_test = data_cfg["n_test"]
        x_train = torch.tensor(inputs_train, dtype=torch.float32).reshape(n_train, res, 4)
        y_train = torch.tensor(outputs_train, dtype=torch.float32).reshape(n_train, res, 3)
        x_test = torch.tensor(inputs_test, dtype=torch.float32).reshape(n_test, res, 4)
        y_test = torch.tensor(outputs_test, dtype=torch.float32).reshape(n_test, res, 3)
    else:
        raise ValueError(f"Unknown model: {model_name}. Config filename must be 'tevp' or 'giesekus'.")

    # ── Normalization ───────────────────────────────────────────────────────
    x_mean, x_std, y_mean, y_std = compute_normalization_stats(x_train, y_train)
    x_train = normalize(x_train, x_mean, x_std)
    y_train = normalize(y_train, y_mean, y_std)
    x_test = normalize(x_test, x_mean, x_std)
    y_test = normalize(y_test, y_mean, y_std)

    # Move stats to device
    x_mean = x_mean.clone().detach().to(device)
    x_std = x_std.clone().detach().to(device)
    y_mean = y_mean.clone().detach().to(device)
    y_std = y_std.clone().detach().to(device)

    # ── Data loaders ────────────────────────────────────────────────────────
    batch_size = train_cfg["batch_size"]
    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False
    )

    # Temporal grid (query positions)
    gridx = torch.linspace(0, tmax, res, dtype=torch.float32).reshape(1, res, 1).to(device)

    # ── Model ───────────────────────────────────────────────────────────────
    print("Building model...")
    encoder, decoder = build_model(
        input_channels=model_cfg["input_channels"],
        out_channels=model_cfg["out_channels"],
        in_emb_dim=model_cfg["in_emb_dim"],
        out_seq_emb_dim=model_cfg["out_seq_emb_dim"],
        encoder_depth=model_cfg["encoder_depth"],
        decoder_depth=model_cfg["decoder_depth"],
        decoder_scale=model_cfg["decoder_scale"],
        res=res,
    )
    encoder = encoder.to(device)
    decoder = decoder.to(device)

    # ── Optimizer & Scheduler ───────────────────────────────────────────────
    lr = train_cfg["learning_rate"]
    max_iters = train_cfg["max_iters"]
    sched_cfg = train_cfg["scheduler"]

    enc_optim = torch.optim.Adam(encoder.parameters(), lr=lr, weight_decay=train_cfg["weight_decay"])
    dec_optim = torch.optim.Adam(decoder.parameters(), lr=lr, weight_decay=train_cfg["weight_decay"])

    enc_scheduler = OneCycleLR(
        enc_optim, max_lr=lr, total_steps=max_iters,
        div_factor=sched_cfg["div_factor"],
        pct_start=sched_cfg["pct_start"],
        final_div_factor=sched_cfg["final_div_factor"],
    )
    dec_scheduler = OneCycleLR(
        dec_optim, max_lr=lr, total_steps=max_iters,
        div_factor=sched_cfg["div_factor"],
        pct_start=sched_cfg["pct_start"],
        final_div_factor=sched_cfg["final_div_factor"],
    )

    # ── Training loop ───────────────────────────────────────────────────────
    dx = tmax / res
    deriv_weight = train_cfg["derivative_loss_weight"]
    test_every = train_cfg["test_every"]

    ckpt_every = train_cfg.get("ckpt_every", 5000)
    train_losses = []
    test_mse_losses = []
    best_test_mse = float("inf")
    n_iter = 0

    def _save_checkpoint(tag):
        path = os.path.join(args.save_dir, f"{model_name}_{tag}.pt")
        torch.save(
            {
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "x_mean": x_mean.cpu(),
                "x_std": x_std.cpu(),
                "y_mean": y_mean.cpu(),
                "y_std": y_std.cpu(),
                "config": cfg,
                "train_losses": train_losses,
                "test_mse_losses": test_mse_losses,
                "iteration": n_iter,
            },
            path,
        )
        print(f"  Checkpoint saved: {path}")

    with tqdm(total=max_iters) as pbar:
        train_iter = iter(train_loader)

        while n_iter < max_iters:
            encoder.train()
            decoder.train()

            # Get batch (cycle through data)
            try:
                x_batch, y_batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x_batch, y_batch = next(train_iter)

            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            # Prepare positional encoding
            input_pos = gridx.expand(x_batch.shape[0], -1, -1)
            x_input = torch.cat((x_batch, input_pos), dim=-1)

            # Forward pass
            z = encoder(x_input, input_pos)
            pred = decoder(z, input_pos, input_pos)

            # Loss computation
            pred_loss = relative_loss(pred, y_batch)
            loss = pred_loss

            if deriv_weight > 0:
                deriv_loss = relative_loss(central_diff(pred, dx), central_diff(y_batch, dx))
                loss = loss + deriv_weight * deriv_loss

            mse = torch.nn.functional.mse_loss(pred, y_batch)
            train_losses.append(mse.item())

            # Backward pass
            enc_optim.zero_grad()
            dec_optim.zero_grad()
            loss.backward()
            enc_optim.step()
            dec_optim.step()
            enc_scheduler.step()
            dec_scheduler.step()

            # Logging
            desc = f"MSE: {mse.item()*1e4:.2f}e-4 | Rel: {pred_loss.item()*1e4:.1f}e-4"
            if deriv_weight > 0:
                desc += f" | Deriv: {deriv_loss.item()*1e4:.1f}e-4"
            desc += f" | Iter {n_iter}/{max_iters}"
            pbar.set_description(desc)
            pbar.update(1)
            n_iter += 1

            # ── Periodic evaluation ─────────────────────────────────────────
            if n_iter % test_every == 0:
                print("\nEvaluating...")
                encoder.eval()
                decoder.eval()

                test_rel_losses = []
                test_mses = []

                with torch.no_grad():
                    for x_t, y_t in test_loader:
                        x_t, y_t = x_t.to(device), y_t.to(device)
                        pos = gridx.expand(x_t.shape[0], -1, -1)
                        x_in = torch.cat((x_t, pos), dim=-1)

                        z_t = encoder(x_in, pos)
                        pred_t = decoder(z_t, pos, pos)

                        test_rel_losses.append(relative_loss(pred_t, y_t).item())
                        test_mses.append(torch.nn.functional.mse_loss(pred_t, y_t).item())

                avg_rel = np.mean(test_rel_losses)
                avg_mse = np.mean(test_mses)
                test_mse_losses.append(avg_mse)
                print(f"  Test relative loss: {avg_rel*1e4:.2f}e-4 | Test MSE: {avg_mse*1e4:.4f}e-4")

                # Save best model
                if avg_mse < best_test_mse:
                    best_test_mse = avg_mse
                    _save_checkpoint("best")

            # Periodic checkpoint
            if n_iter % ckpt_every == 0 and n_iter > 0:
                _save_checkpoint(f"iter{n_iter}")

    # ── Save final checkpoint ───────────────────────────────────────────────
    _save_checkpoint("final")


if __name__ == "__main__":
    main()