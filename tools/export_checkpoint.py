"""Convert a checkpoint written during the original experiments into the release format.

The release format (rheoformer.utils.save_checkpoint) holds the model weights, the
release config, the normalization statistics and a `provenance` entry with the
original file and its training settings. Optimizer states are dropped.

    # rheometric (1D) checkpoint: normalization is stored in the original file
    python tools/export_checkpoint.py rheometric --source <orig.pt> \
        --config configs/rheometric/tevp.yaml --n_train 1000 --out checkpoints/rheometric/tevp_N1000.pt

    # 2D checkpoint: normalization is recomputed from the training simulations
    python tools/export_checkpoint.py flow2d --source <orig.ckpt> \
        --config configs/flow2d/contraction_oldroydb_N64.yaml --out checkpoints/flow2d/contraction_oldroydb_N64.pt

The original 2D models contain two layers that are created but never used in the
forward pass (encoder.combine_embedding, decoder.combine_layer); their weights are
dropped. Checkpoints written with the earlier public code name the decoder
cross-attention `cross_attn`; it is renamed to `cross_attn_module`.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rheoformer.flows2d import FlowDataset, read_split  # noqa: E402
from rheoformer.models import build_flow2d_model, build_rheometric_model  # noqa: E402
from rheoformer.utils import load_config, save_checkpoint  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
UNUSED = ("combine_embedding.", "combine_layer.")


def clean_state_dict(sd):
    sd = {k.replace(".cross_attn.", ".cross_attn_module."): v for k, v in sd.items()}
    return {k: v for k, v in sd.items() if not k.startswith(UNUSED)}


def load_weights(encoder, decoder, ckpt):
    encoder.load_state_dict(clean_state_dict(ckpt["encoder"]), strict=True)
    decoder.load_state_dict(clean_state_dict(ckpt["decoder"]), strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["rheometric", "flow2d"])
    parser.add_argument("--source", required=True, help="original checkpoint")
    parser.add_argument("--config", required=True, help="release config describing the model")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_train", type=int, help="rheometric: data.n_train of this model")
    parser.add_argument("--seed", type=int, help="rheometric: PyTorch seed of this model's training run")
    parser.add_argument("--data_root", default=os.path.join(REPO, "data"))
    parser.add_argument("--note", default="", help="free-text provenance note")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = torch.load(args.source, map_location="cpu", weights_only=False)
    provenance = {"source": os.path.abspath(args.source), "note": args.note}

    if args.kind == "rheometric":
        if args.n_train is not None:
            cfg["data"]["n_train"] = args.n_train
        if args.seed is not None:
            cfg["seed"] = args.seed
        encoder, decoder = build_rheometric_model(cfg["model"], cfg["data"]["resolution"])
        load_weights(encoder, decoder, ckpt)
        norm = {k: ckpt[k].numpy() for k in ("x_mean", "x_std", "y_mean", "y_std")}
        if ckpt.get("use_alpha"):  # multi-alpha models (SI Section F): fixed linear map of the alpha input
            norm.update(alpha_shift=np.float32(ckpt["alpha_shift"]), alpha_scale=np.float32(ckpt["alpha_scale"]))
        provenance["original_config"] = ckpt.get("config", ckpt.get("meta"))
        iteration = ckpt.get("iteration")
    else:
        data = cfg["data"]
        encoder, decoder = build_flow2d_model(cfg["model"], data["tw"])
        load_weights(encoder, decoder, ckpt)
        norm = FlowDataset(read_split(args.data_root, data["split"], "train"), data["tw"], data["interval"]).stats
        iteration = ckpt.get("n_iter")

    save_checkpoint(args.out, encoder, decoder, cfg, norm, iteration, provenance=provenance)
    print(f"{args.out}: iteration {iteration}, normalization "
          + ", ".join(f"{k}={np.round(np.asarray(v), 6).tolist()}" for k, v in norm.items()))


if __name__ == "__main__":
    main()
