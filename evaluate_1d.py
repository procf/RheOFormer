"""
RheOFormer evaluation script for canonical rheological tests.

Loads a trained checkpoint and evaluates on canonical flow protocols:
  - TEVP: grf, oscillatory, steady_shear, step_down
  - Giesekus: grf, extensional, pure_shear, simple_shear

The 'grf' protocol generates random test inputs from a Gaussian Random Field,
which is the same distribution used during training. This is the recommended
protocol for the extrapolation study (varying --output_scale).

Usage:
    python evaluate_1d.py --checkpoint TEVP_Results/checkpoints/tevp_best.pt --protocol oscillatory
    python evaluate_1d.py --checkpoint Giesekus_Results/checkpoints/giesekus_best.pt --protocol extensional

    # Extrapolation study: test with larger deformation rates than training
    python evaluate_1d.py --checkpoint TEVP_Results/checkpoints/tevp_best.pt --protocol grf --output_scale 2.0

By default the config used at training time is read from the checkpoint and
results are written to <log_dir>/results/. Pass --config or --save_dir to override.
"""

import argparse
import os

import numpy as np
import torch
from jax import random
from torch.utils.data import DataLoader, TensorDataset

from utils.rheometric_utils import relative_loss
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
    parser = argparse.ArgumentParser(description="Evaluate RheOFormer on canonical tests")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--config", type=str, default=None,
                        help="Optional YAML config override; default reads cfg from the checkpoint")
    parser.add_argument("--protocol", type=str, required=True,
                        help="Test protocol: 'grf' for random GRF inputs, or a canonical test name")
    parser.add_argument("--n_test", type=int, default=10, help="Number of test samples")
    parser.add_argument("--n_train", type=int, default=None, help="Override data.n_train from config")
    parser.add_argument("--seed", type=int, default=0, help="JAX random seed for test data")
    parser.add_argument("--output_scale", type=float, default=None,
                        help="Override GRF output_scale for test data generation")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Override results directory (defaults to <log_dir>/results from config)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load checkpoint ─────────────────────────────────────────────────────
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if args.config is not None:
        from utils.rheometric_utils import load_config
        cfg = load_config(args.config)
    else:
        cfg = ckpt["config"]
    model_name = os.path.splitext(os.path.basename(args.checkpoint))[0].split("_")[0]

    log_dir = cfg.get("log_dir", f"./{model_name}_Results")
    save_dir = args.save_dir if args.save_dir is not None else os.path.join(log_dir, "results")
    os.makedirs(save_dir, exist_ok=True)
    args.save_dir = save_dir
    print(f"Log directory:    {log_dir}")
    print(f"Saving results →  {save_dir}")

    x_mean = ckpt["x_mean"].to(device)
    x_std = ckpt["x_std"].to(device)
    y_mean = ckpt["y_mean"].to(device)
    y_std = ckpt["y_std"].to(device)

    data_cfg = cfg["data"]
    if args.n_train is not None:
        data_cfg["n_train"] = args.n_train

    model_cfg = cfg["model"]
    res = data_cfg["resolution"]
    tmax = data_cfg["tmax"]

    # ── Build model ─────────────────────────────────────────────────────────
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
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    encoder = encoder.to(device).eval()
    decoder = decoder.to(device).eval()

    # ── Generate test data ──────────────────────────────────────────────────
    key_test = random.PRNGKey(args.seed)

    if model_name == "tevp":
        params = cfg.get("material")
        grf = dict(cfg.get("grf"))  # copy to avoid mutating saved config

        if args.output_scale is not None:
            grf["output_scale"] = args.output_scale

        if args.protocol == "grf":
            from data.tevp_data import generate_grf_data
            inputs_raw, outputs_raw = generate_grf_data(
                key_test, args.n_test, res, tmax, params, grf
            )
        else:
            from data.tevp_data import generate_test_data
            inputs_raw, outputs_raw = generate_test_data(
                key_test, args.n_test, res, tmax, args.protocol, params, grf
            )

        x_test = torch.tensor(inputs_raw, dtype=torch.float32).reshape(-1, res, 1)
        y_test = torch.tensor(outputs_raw, dtype=torch.float32).reshape(-1, res, 2)

    elif model_name == "giesekus":
        params = cfg.get("material")
        grf = dict(cfg.get("grf"))  # copy to avoid mutating saved config

        if args.output_scale is not None:
            grf["output_scale"] = args.output_scale

        if args.protocol == "grf":
            from data.giesekus_data import generate_grf_data
            inputs_raw, outputs_raw = generate_grf_data(
                key_test, args.n_test, res, tmax, params, grf
            )
        else:
            from data.giesekus_data import generate_test_data
            inputs_raw, outputs_raw = generate_test_data(
                key_test, args.n_test, res, tmax, args.protocol, params, grf
            )

        x_test = torch.tensor(inputs_raw, dtype=torch.float32).reshape(-1, res, 4)
        y_test = torch.tensor(outputs_raw, dtype=torch.float32).reshape(-1, res, 3)
    else:
        raise ValueError(f"Cannot determine model type from checkpoint name: {model_name}")

    # ── Normalize and run inference ─────────────────────────────────────────
    x_test_norm = (x_test - x_mean.cpu()) / x_std.cpu()
    y_test_norm = (y_test - y_mean.cpu()) / y_std.cpu()

    gridx = torch.linspace(0, tmax, res, dtype=torch.float32).reshape(1, res, 1).to(device)

    loader = DataLoader(
        TensorDataset(x_test_norm, y_test_norm), batch_size=args.n_test, shuffle=False
    )

    all_pred = []
    all_gt = []
    all_input = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            pos = gridx.expand(x_batch.shape[0], -1, -1)
            x_in = torch.cat((x_batch, pos), dim=-1)

            z = encoder(x_in, pos)
            pred = decoder(z, pos, pos)

            # Compute loss in normalized space
            rel = relative_loss(pred, y_batch)
            mse = torch.nn.functional.mse_loss(pred, y_batch)
            print(f"Relative loss: {rel.item()*1e4:.4f}e-4 | MSE: {mse.item()*1e4:.6f}e-4")

            # Denormalize for saving/plotting
            pred_denorm = pred * y_std + y_mean
            y_denorm = y_batch * y_std + y_mean
            x_denorm = x_batch * x_std + x_mean

            all_pred.append(pred_denorm.cpu())
            all_gt.append(y_denorm.cpu())
            all_input.append(x_denorm.cpu())

    all_pred = torch.cat(all_pred, dim=0).numpy()
    all_gt = torch.cat(all_gt, dim=0).numpy()
    all_input = torch.cat(all_input, dim=0).numpy()

    # ── Save results ────────────────────────────────────────────────────────
    scale_tag = f"_scale{args.output_scale}" if args.output_scale is not None else ""
    out_path = os.path.join(
        args.save_dir,
        f"{model_name}_{args.protocol}{scale_tag}_N{data_cfg['n_train']}.npz",
    )
    np.savez(
        out_path,
        predictions=all_pred,
        ground_truth=all_gt,
        inputs=all_input,
        time=np.linspace(0, tmax, res),
    )
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()