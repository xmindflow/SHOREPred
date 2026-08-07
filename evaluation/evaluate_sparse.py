#!/usr/bin/env python3
"""Evaluate a trained checkpoint on every sparse shell / gradient-count setting.

This reproduces the sparse evaluation grid reported in the paper: for each
non-empty combination of the b = 1000, 2000 and 3000 shells and each retained
gradient count k in {5, 10, 15, 20, 25, 30, 40, 50}, the model receives only
the corresponding masked measurements and is scored on the dense reference
signal. Results are written as a single JSON file keyed by
``<k>_<shells joined by _>``.

The model architecture is rebuilt from the ``experiment.json`` written next to
the checkpoint during training, so no architecture flags need to be repeated.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import (
    SPATIAL_DIM,
    BaseDatasetFinalMMapCompactNeighbour,
    BaseDatasetFinalMMapNeighbour,
    BaseDatasetFinalRAMCompactNeighbour,
)
from evaluation import evaluate_model_final_mask
from trainers.base_trainer_final import BaseTrainerFinal


def load_experiment_args(path):
    payload = json.loads(path.read_text())
    arguments = payload.get("arguments", payload)
    if not isinstance(arguments, dict):
        raise ValueError(f"{path} does not contain an arguments object")
    return arguments


def make_test_dataset(args):
    common = dict(
        root_dir=args.data_path,
        mode="test",
        shuffle=False,
        rand_bvec_rotate=0,
        rotate_bvecs=args.rotate_bvecs,
        drop_signals=True,
        center_only=args.center_only,
        whole_brain=args.whole_brain,
        patient_list=args.patient_list,
    )
    if args.dataset_type == "base_final_mmap_neighbor":
        return BaseDatasetFinalMMapNeighbour(**common)
    if args.dataset_type == "base_final_mmap_compact_neighbor":
        return BaseDatasetFinalMMapCompactNeighbour(**common)
    if args.dataset_type == "base_final_ram_compact_neighbor":
        if getattr(args, "eval_data_in_ram", False):
            return BaseDatasetFinalRAMCompactNeighbour(
                **common, show_progress=args.show_progress
            )
        return BaseDatasetFinalMMapCompactNeighbour(**common)
    raise ValueError(f"Unknown dataset type: {args.dataset_type}")


def build_model(args):
    trainer = BaseTrainerFinal.__new__(BaseTrainerFinal)
    trainer.args = args
    trainer.spatial_dim = None if args.center_only else SPATIAL_DIM
    return trainer._get_network()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained checkpoint over all retained-gradient counts "
            "and shell combinations."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--experiment_config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--amp", type=int, choices=(0, 1), default=None)
    parser.add_argument("--show_progress", type=int, choices=(0, 1), default=1)
    cli = parser.parse_args()

    saved = load_experiment_args(cli.experiment_config)
    overrides = {
        "data_path": cli.data_path,
        "device": cli.device,
        "val_batch_size": cli.batch_size,
        "eval_num_workers": cli.num_workers,
        "amp": cli.amp,
    }
    saved.update({key: value for key, value in overrides.items() if value is not None})
    saved["show_progress"] = cli.show_progress
    saved["signal_drop"] = 1
    saved.setdefault("eval_num_workers", 8)
    saved.setdefault("eval_data_in_ram", 0)
    saved.setdefault("use_spatial_context", 1)
    saved.setdefault("network", "spatial_invariant_att_set_lite_strong")
    args = SimpleNamespace(**saved)

    device = torch.device(args.device)
    dataset = make_test_dataset(args)
    model = build_model(args)
    checkpoint = torch.load(cli.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.to(device).eval()

    results = evaluate_model_final_mask(
        dataset=dataset,
        model=model,
        device=device,
        verbose=bool(args.show_progress),
        amp=bool(args.amp),
        batch_size=args.val_batch_size,
        mode="test",
        use_bval_as_input=args.use_bval_as_input,
        with_mask=True,
        dim=None if args.center_only else SPATIAL_DIM,
        num_workers=args.eval_num_workers,
    )

    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} sparse evaluation settings to {cli.output}")


if __name__ == "__main__":
    main()
