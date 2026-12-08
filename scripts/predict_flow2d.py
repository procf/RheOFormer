"""Predict the test simulations of a trained 2D RheOFormer and save them in physical units.

    python scripts/predict_flow2d.py --checkpoint checkpoints/flow2d/contraction_oldroydb_N64.pt \
        --out predictions/flow2d/contraction_oldroydb_N64.npz

By default the "test" list of the model's split file is used; --split and --key select
another split file or list.
Output arrays: gt and pred [samples, predicted frames, nodes, 5], inputs
[samples, tw, nodes, 5], pos [nodes, 2], files [samples]. Channels: u_x, u_y, s_xx, s_yy, s_xy.
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rheoformer.flows2d import FlowDataset, denormalize, read_split  # noqa: E402
from rheoformer.metrics import relative_error_field  # noqa: E402
from rheoformer.models import build_flow2d_model  # noqa: E402
from rheoformer.training import predict_flow2d  # noqa: E402
from rheoformer.utils import load_checkpoint  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True, help="output .npz")
    parser.add_argument("--data_root", default=os.path.join(REPO, "data"))
    parser.add_argument("--split", help="split file (relative to data_root); default: the model's own")
    parser.add_argument("--key", default="test", help="list of the split file to predict")
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint)
    cfg, stats = ckpt["config"], ckpt["normalization"]
    data = cfg["data"]

    split = args.split or data["split"]
    files = read_split(args.data_root, split, args.key)
    test_set = FlowDataset(files, data["tw"], data["interval"], stats=stats)
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    encoder, decoder = build_flow2d_model(cfg["model"], data["tw"])
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    pred, gt = predict_flow2d(encoder.to(device), decoder.to(device), loader, device)
    pred, gt = denormalize(pred, stats), denormalize(gt, stats)

    err = relative_error_field(pred, gt).mean(axis=0)
    print(f"{cfg['name']} on {split}: E_c " + " ".join(f"{e:.4f}" for e in err))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, gt=gt.astype(np.float32), pred=pred.astype(np.float32),
                        inputs=denormalize(test_set.fields[:, : data["tw"]], stats).astype(np.float32),
                        pos=test_set.pos[0], files=np.array([os.path.basename(f) for f in files]))


if __name__ == "__main__":
    main()
