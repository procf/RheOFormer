"""Train RheOFormer on a canonical 2D flow (contraction or wake).

    python scripts/train_flow2d.py --config configs/flow2d/contraction_oldroydb_N64.yaml --out runs/contraction_oldroydb_N64

The train/test files are listed in the split file named in the config
(data/splits/*.json); --data_root points to the downloaded data (default: data/).
Writes <out>/model.pt (weights, config, normalization) and <out>/history.csv.
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rheoformer.flows2d import CHANNELS, FlowDataset, read_split  # noqa: E402
from rheoformer.models import build_flow2d_model, count_parameters  # noqa: E402
from rheoformer.training import fit_flow2d  # noqa: E402
from rheoformer.utils import load_config, save_checkpoint, set_seed  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--data_root", default=os.path.join(REPO, "data"))
    parser.add_argument("--seed", type=int, help="override training.seed")
    parser.add_argument("--loss", help="override training.loss (loss ablation)")
    parser.add_argument("--tf32", action="store_true", help="TF32 matmuls (used for the timings of Table S6)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg["training"]
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.loss is not None:
        train_cfg["loss"] = args.loss
    if args.tf32:
        train_cfg["tf32"] = True

    set_seed(train_cfg["seed"])
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = train_cfg["tf32"]
    torch.backends.cudnn.allow_tf32 = train_cfg["tf32"]
    torch.multiprocessing.set_sharing_strategy("file_system")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = cfg["data"]
    train_set = FlowDataset(read_split(args.data_root, data["split"], "train"), data["tw"], data["interval"])
    test_set = FlowDataset(read_split(args.data_root, data["split"], "test"), data["tw"], data["interval"],
                           stats=train_set.stats)
    loader_kw = dict(batch_size=train_cfg["batch_size"], num_workers=train_cfg["num_workers"],
                     pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kw)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kw)

    encoder, decoder = build_flow2d_model(cfg["model"], data["tw"])
    encoder, decoder = encoder.to(device), decoder.to(device)
    print(f"{cfg['name']}: {len(train_set)} training / {len(test_set)} test simulations, "
          f"{count_parameters(encoder, decoder):,} parameters, loss {train_cfg['loss']}, device {device}")

    history = fit_flow2d(encoder, decoder, train_loader, test_loader, train_set.stats, train_cfg, device)

    os.makedirs(args.out, exist_ok=True)
    save_checkpoint(os.path.join(args.out, "model.pt"), encoder, decoder, cfg, train_set.stats,
                    train_cfg["iters"])
    rows = [[it, loss, *err] for it, loss, err in history]
    np.savetxt(os.path.join(args.out, "history.csv"), np.array(rows), delimiter=",", comments="",
               header="iteration,train_loss," + ",".join(f"test_relL2_{c}" for c in CHANNELS))


if __name__ == "__main__":
    main()
