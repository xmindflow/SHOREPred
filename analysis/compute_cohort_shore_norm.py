import argparse
import json
from pathlib import Path

import numpy as np


GROUPS = [
    {"name": "n0_l0", "l": 0, "indices": [0]},
    {"name": "n1_l0", "l": 0, "indices": [1]},
    {"name": "n2_l0", "l": 0, "indices": [2]},
    {"name": "n3_l0", "l": 0, "indices": [3]},

    {"name": "n2_l2", "l": 2, "indices": list(range(4, 9))},
    {"name": "n3_l2", "l": 2, "indices": list(range(9, 14))},
    {"name": "n4_l2", "l": 2, "indices": list(range(14, 19))},

    {"name": "n4_l4", "l": 4, "indices": list(range(19, 28))},
    {"name": "n5_l4", "l": 4, "indices": list(range(28, 37))},

    {"name": "n6_l6", "l": 6, "indices": list(range(37, 50))},
]


# The model operates on a single volumetric 3x3x3 neighborhood.
SPATIAL_TEXT = "3x3x3"


def resolve_patient_list_path(patient_list):
    path = Path(patient_list)
    if patient_list == "whole":
        path = Path(__file__).resolve().parents[1] / "whole_subject_list.json"
    return path.resolve()


def default_output_path(split_path):
    return Path("normalization_stats") / (
        f"{split_path.stem}_shore_coeff_stats_rotation_aware_{SPATIAL_TEXT}.npz"
    )


def load_training_files(data_path, patient_list):
    split_path = resolve_patient_list_path(patient_list)
    with split_path.open("r", encoding="utf-8") as f:
        split = json.load(f)

    if "train" not in split:
        raise ValueError(f"{split_path} is missing the 'train' split.")
    if not isinstance(split["train"], list) or not split["train"]:
        raise ValueError(f"{split_path} must contain a non-empty 'train' list.")

    data_path = Path(data_path).resolve()
    suffix = SPATIAL_TEXT
    subject_ids = [str(subject_id) for subject_id in split["train"]]
    files = [
        data_path / subject_id / f"{subject_id}_shore_coeffs_{suffix}.npy"
        for subject_id in subject_ids
    ]
    missing = [path for path in files if not path.is_file()]
    if missing:
        preview = "\n".join(f"  {path}" for path in missing[:10])
        remainder = len(missing) - 10
        if remainder > 0:
            preview += f"\n  ... and {remainder} more"
        raise FileNotFoundError(
            f"{len(missing)} training SHORE coefficient file(s) are missing:\n{preview}"
        )

    return files, split_path


def validate_array(arr, path):
    if arr.ndim != 2 or arr.shape[1] != 50:
        raise ValueError(f"{path} has shape {arr.shape}, expected (n_voxels, 50).")


def iter_chunks(arr, chunk_size):
    for start in range(0, arr.shape[0], chunk_size):
        end = min(start + chunk_size, arr.shape[0])
        yield arr[start:end]


def compute_cohort_rotation_aware_norm(files, chunk_size=500_000, eps=1e-6, finite_only=True):
    l0_indices = np.array([0, 1, 2, 3], dtype=np.int64)

    l0_sum = np.zeros(4, dtype=np.float64)
    l0_sumsq = np.zeros(4, dtype=np.float64)
    l0_count = np.zeros(4, dtype=np.float64)

    block_sumsq = {g["name"]: 0.0 for g in GROUPS if g["l"] > 0}
    block_count = {g["name"]: 0 for g in GROUPS if g["l"] > 0}

    total_voxels = 0
    used_voxels = 0
    subject_info = []

    for path in files:
        arr = np.load(path, mmap_mode="r")
        validate_array(arr, path)

        subject_total = arr.shape[0]
        subject_used = 0

        for chunk in iter_chunks(arr, chunk_size):
            chunk = np.asarray(chunk, dtype=np.float64)
            total_voxels += chunk.shape[0]

            if finite_only:
                valid = np.isfinite(chunk).all(axis=1)
                chunk = chunk[valid]

            if chunk.shape[0] == 0:
                continue

            used_voxels += chunk.shape[0]
            subject_used += chunk.shape[0]

            l0 = chunk[:, l0_indices]
            l0_valid = np.isfinite(l0)

            l0_sum += np.where(l0_valid, l0, 0.0).sum(axis=0)
            l0_sumsq += np.where(l0_valid, l0 * l0, 0.0).sum(axis=0)
            l0_count += l0_valid.sum(axis=0)

            for group in GROUPS:
                if group["l"] == 0:
                    continue

                idx = np.array(group["indices"], dtype=np.int64)
                block = chunk[:, idx]

                if finite_only:
                    block_valid = np.isfinite(block)
                    block_sumsq[group["name"]] += np.where(block_valid, block * block, 0.0).sum()
                    block_count[group["name"]] += int(block_valid.sum())
                else:
                    block_sumsq[group["name"]] += np.square(block).sum()
                    block_count[group["name"]] += block.size

        subject_info.append(
            {
                "file": str(path),
                "total_voxels": int(subject_total),
                "used_voxels": int(subject_used),
            }
        )

    if used_voxels == 0:
        raise ValueError("No valid voxels found.")

    mu = np.zeros(50, dtype=np.float32)
    scale = np.zeros(50, dtype=np.float32)
    block_id = np.zeros(50, dtype=np.int64)
    l_values = np.zeros(50, dtype=np.int64)

    l0_mean = l0_sum / np.maximum(l0_count, 1.0)
    l0_var = (l0_sumsq / np.maximum(l0_count, 1.0)) - l0_mean * l0_mean
    l0_std = np.sqrt(np.maximum(l0_var, 0.0))
    l0_std = np.maximum(l0_std, eps)

    block_stats = []

    for bid, group in enumerate(GROUPS):
        idx = np.array(group["indices"], dtype=np.int64)
        l = group["l"]

        block_id[idx] = bid
        l_values[idx] = l

        if l == 0:
            local_pos = idx[0]
            mu[idx] = l0_mean[local_pos]
            scale[idx] = l0_std[local_pos]

            saved_mu = float(mu[idx][0])
            saved_scale = float(scale[idx][0])
        else:
            count = max(block_count[group["name"]], 1)
            block_scale = np.sqrt(block_sumsq[group["name"]] / count)
            block_scale = max(float(block_scale), eps)

            mu[idx] = 0.0
            scale[idx] = block_scale

            saved_mu = 0.0
            saved_scale = block_scale

        block_stats.append(
            {
                "block_id": bid,
                "name": group["name"],
                "l": l,
                "indices": group["indices"],
                "mu": saved_mu,
                "scale": saved_scale,
            }
        )

    metadata = {
        "normalization": {
            "type": "rotation-aware block-wise SHORE normalization",
            "l0": "per-coefficient mean/std over all training voxels",
            "l_gt_0": "zero mean, shared RMS scale per (n,l) block over all training voxels",
            "std_definition": "population std, ddof=0",
            "weighting": "voxel-pooled across subjects",
        },
        "n_subjects": len(files),
        "total_voxels": int(total_voxels),
        "used_voxels": int(used_voxels),
        "eps": eps,
        "finite_only": finite_only,
        "subjects": subject_info,
        "blocks": block_stats,
    }

    return mu, scale, block_id, l_values, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Root directory containing one directory per subject.",
    )
    parser.add_argument(
        "--patient_list",
        type=str,
        default="whole",
        help="Subject split JSON path, or 'whole' for the checked-in split file.",
    )
    parser.add_argument(
        "--out_npz",
        type=str,
        default=None,
        help=(
            "Output path. Defaults to "
            f"<patient-list-json-stem>_shore_coeff_stats_rotation_aware_{SPATIAL_TEXT}.npz."
        ),
    )
    parser.add_argument("--chunk_size", type=int, default=500_000)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--allow_nan", action="store_true")
    args = parser.parse_args()

    files, split_path = load_training_files(
        data_path=args.data_path,
        patient_list=args.patient_list,
    )

    mu, scale, block_id, l_values, metadata = compute_cohort_rotation_aware_norm(
        files=files,
        chunk_size=args.chunk_size,
        eps=args.eps,
        finite_only=not args.allow_nan,
    )

    metadata["data_path"] = str(Path(args.data_path).resolve())
    metadata["patient_list"] = str(split_path)
    metadata["split"] = "train"
    metadata["spatial_text"] = SPATIAL_TEXT

    out_npz = Path(args.out_npz) if args.out_npz else default_output_path(split_path)
    out_json = out_npz.with_suffix(".json")
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        out_npz,
        shore_mu=mu,
        shore_std=scale,
        shore_block_id=block_id,
        shore_l_values=l_values,
    )

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Subjects: {metadata['n_subjects']}")
    print(f"Used voxels: {metadata['used_voxels']}")
    print(f"Saved: {out_npz}")
    print(f"Saved: {out_json}")
    print("shore_mu:")
    print(mu)
    print("shore_scale:")
    print(scale)


if __name__ == "__main__":
    main()
