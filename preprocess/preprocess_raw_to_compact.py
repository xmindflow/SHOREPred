#!/usr/bin/env python3
"""Preprocess raw HCP NIfTI data into the compact storage format used for training.

For each subject this script normalizes the diffusion signal by the b0 signal,
extracts the 3x3x3 white-matter neighborhoods, fits radial-order-6
SHORE coefficients to every center voxel as the dense supervision target, and
stores each required signal voxel exactly once together with patch-index maps.
Antipodal sparse-sampling banks are generated in the same pass unless an
existing bank is supplied with ``--antipodal_root``.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from dipy.core.gradients import gradient_table
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.shore import ShoreModel, shore_matrix

try:
    from preprocess.antipodal import build_antipodal_indices
    from preprocess.common import (
        BIG_DELTA,
        EPS,
        SHORE_LAMBDA_L,
        SHORE_LAMBDA_N,
        SHORE_RADIAL_ORDER,
        SHORE_ZETA,
        SMALL_DELTA,
        SPATIAL_TEXT,
        CENTER_INDEX,
        NEIGHBOR_OFFSETS,
        get_patch_center_coords,
        normalize_bvecs,
    )
except ModuleNotFoundError:  # allow running the file directly
    from antipodal import build_antipodal_indices
    from common import (
        BIG_DELTA,
        EPS,
        SHORE_LAMBDA_L,
        SHORE_LAMBDA_N,
        SHORE_RADIAL_ORDER,
        SHORE_ZETA,
        SMALL_DELTA,
        SPATIAL_TEXT,
        CENTER_INDEX,
        NEIGHBOR_OFFSETS,
        get_patch_center_coords,
        normalize_bvecs,
    )


def build_unique_coordinates_and_maps(center_coords):
    """Deduplicate the neighborhood voxels and map each patch onto them.

    Returns the unique voxel coordinates (V_unique, 3) and the patch-index map
    (V, 27) that recovers each 3x3x3 neighborhood from them.
    """
    neighbors = (
        center_coords[:, None, :] + NEIGHBOR_OFFSETS[None, :, :]
    ).reshape(-1, 3)

    unique_coords, inverse = np.unique(neighbors, axis=0, return_inverse=True)
    patch_indices = inverse.reshape(
        len(center_coords), len(NEIGHBOR_OFFSETS)
    ).astype(np.int32, copy=False)
    return unique_coords.astype(np.int16, copy=False), patch_indices


def extract_unique_normalized_signals(dataobj, b0_idx, unique_coords, use_mean_b0):
    raw = np.asanyarray(dataobj, dtype=np.float32)
    if use_mean_b0:
        s0 = np.mean(raw[..., b0_idx], axis=-1, keepdims=True)
    else:
        s0 = np.median(raw[..., b0_idx], axis=-1, keepdims=True)
    s0 = np.maximum(s0, EPS)

    x, y, z = unique_coords.T.astype(np.intp)
    diffusion = raw[x, y, z][:, ~b0_idx] / s0[x, y, z]
    unique_signals = np.empty(
        (len(unique_coords), diffusion.shape[-1] + 1), dtype=np.float32
    )
    unique_signals[:, 0] = 1.0
    unique_signals[:, 1:] = diffusion
    return unique_signals, s0


def validate_compact_arrays(unique_coords, unique_signals, center_coords, patch_indices):
    expected_shape = (len(center_coords), len(NEIGHBOR_OFFSETS))
    if patch_indices.shape != expected_shape:
        raise ValueError(
            f"{SPATIAL_TEXT} patch indices have shape {patch_indices.shape}, "
            f"expected {expected_shape}."
        )
    expected_neighbor_coords = (
        center_coords[:, None, :] + NEIGHBOR_OFFSETS[None, :, :]
    )
    actual_neighbor_coords = unique_coords[patch_indices]
    if not np.array_equal(actual_neighbor_coords, expected_neighbor_coords):
        raise ValueError(f"{SPATIAL_TEXT} compact neighbor positions are incorrect.")
    if not np.array_equal(
        unique_coords[patch_indices[:, CENTER_INDEX]], center_coords
    ):
        raise ValueError(f"{SPATIAL_TEXT} compact center positions are incorrect.")

    if unique_signals.shape[0] != unique_coords.shape[0]:
        raise ValueError("Unique signal and coordinate row counts differ.")
    if not np.isfinite(unique_signals).all():
        raise ValueError("Compact signals contain non-finite values.")


def resolve_raw_paths(raw_root, subject_id):
    subject_root = raw_root / subject_id / "T1w"
    diffusion_root = subject_root / "Diffusion"
    paths = {
        "dwi": diffusion_root / "data.nii.gz",
        "bvals": diffusion_root / "bvals",
        "bvecs": diffusion_root / "bvecs",
        "wm_mask": subject_root / "WM_mask_in_DWI.nii.gz",
    }
    missing = [path for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing raw subject file(s):\n" + "\n".join(f"  {path}" for path in missing)
        )
    return paths


def write_antipodal_indices(output_dir, subject_id, bvals, bvecs, antipodal_root=None):
    """Copy a precomputed antipodal bank, or build one from the gradient table."""
    destination = output_dir / f"{subject_id}_antipodal_indices.pt"
    if antipodal_root is not None:
        source = antipodal_root / subject_id / f"{subject_id}_antipodal_indices.pt"
        if not source.is_file():
            raise FileNotFoundError(f"Antipodal-index file not found: {source}")
        shutil.copy2(source, destination)
        return

    torch.save(build_antipodal_indices(bvals, bvecs), destination)


def preprocess_subject(
    raw_root,
    output_root,
    subject_id,
    antipodal_root=None,
    use_mean_b0=True,
    require_full_wm_neighborhood=True,
    overwrite=False,
):
    final_dir = output_root / subject_id
    temp_dir = output_root / f".{subject_id}.raw-compact.tmp"
    backup_dir = output_root / f".{subject_id}.raw-compact.backup"
    if final_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output subject already exists: {final_dir}. Use --overwrite to replace it."
        )
    shutil.rmtree(temp_dir, ignore_errors=True)
    shutil.rmtree(backup_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True)

    try:
        raw_paths = resolve_raw_paths(raw_root, subject_id)
        image = nib.load(str(raw_paths["dwi"]))
        bvals, bvecs = read_bvals_bvecs(
            str(raw_paths["bvals"]), str(raw_paths["bvecs"])
        )
        bvecs = normalize_bvecs(bvecs, bvals, b0_threshold=50)
        b0_idx = bvals < 50
        if not np.any(b0_idx):
            raise ValueError(f"Subject {subject_id} has no b0 volumes.")

        wm_mask = nib.load(str(raw_paths["wm_mask"])).get_fdata() > 0
        center_coords = get_patch_center_coords(
            wm_mask,
            require_full_wm_neighborhood=require_full_wm_neighborhood,
        )
        unique_coords, patch_indices = build_unique_coordinates_and_maps(
            center_coords
        )
        unique_signals, s0 = extract_unique_normalized_signals(
            image.dataobj, b0_idx, unique_coords, use_mean_b0
        )
        validate_compact_arrays(
            unique_coords, unique_signals, center_coords, patch_indices
        )

        final_bvals = np.concatenate([[0.0], bvals[~b0_idx]]).astype(np.float32)
        final_bvecs = np.concatenate(
            [np.zeros((1, 3), dtype=np.float32), bvecs[~b0_idx]], axis=0
        ).astype(np.float32)
        gtab = gradient_table(
            final_bvals,
            final_bvecs,
            big_delta=BIG_DELTA,
            small_delta=SMALL_DELTA,
            b0_threshold=50,
        )
        shore_model = ShoreModel(
            gtab,
            radial_order=SHORE_RADIAL_ORDER,
            zeta=SHORE_ZETA,
            lambdaN=SHORE_LAMBDA_N,
            lambdaL=SHORE_LAMBDA_L,
        )
        shore_phi_matrix = shore_matrix(
            shore_model.radial_order,
            shore_model.zeta,
            shore_model.gtab,
            shore_model.tau,
        ).astype(np.float32)

        np.save(temp_dir / f"{subject_id}_signal_coords.npy", unique_coords)
        np.save(temp_dir / f"{subject_id}_signals_unique.npy", unique_signals)
        np.save(temp_dir / f"{subject_id}_shore_matrix.npy", shore_phi_matrix)
        center_signals = unique_signals[patch_indices[:, CENTER_INDEX]]
        shore_coeffs = shore_model.fit(center_signals).shore_coeff
        np.save(temp_dir / f"{subject_id}_coords_{SPATIAL_TEXT}.npy", center_coords)
        np.save(
            temp_dir / f"{subject_id}_patch_indices_{SPATIAL_TEXT}.npy",
            patch_indices,
        )
        np.save(
            temp_dir / f"{subject_id}_shore_coeffs_{SPATIAL_TEXT}.npy",
            shore_coeffs,
        )

        np.savez_compressed(
            temp_dir / f"{subject_id}_meta.npz",
            bvals=final_bvals,
            bvecs=final_bvecs,
            use_mean_b0=use_mean_b0,
            require_full_wm_neighborhood=require_full_wm_neighborhood,
            S0_whole=s0.astype(np.float32),
        )
        write_antipodal_indices(
            temp_dir,
            subject_id,
            final_bvals,
            final_bvecs,
            antipodal_root=antipodal_root,
        )

        manifest = {
            "format": "shorepred_compact_signals_v1",
            "source": "raw_nifti",
            "subject_id": subject_id,
            "raw_subject_root": str((raw_root / subject_id).resolve()),
            "n_gradients": int(unique_signals.shape[1]),
            "unique_signal_voxels": int(len(unique_coords)),
            "centers_3x3x3": int(len(center_coords)),
            "use_mean_b0": use_mean_b0,
            "require_full_wm_neighborhood": require_full_wm_neighborhood,
            "verification": "compact_positions_exact_passed",
        }
        with (temp_dir / f"{subject_id}_compact_manifest.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(manifest, f, indent=2)

        if final_dir.exists():
            os.replace(final_dir, backup_dir)
        try:
            os.replace(temp_dir, final_dir)
        except Exception:
            if backup_dir.exists():
                os.replace(backup_dir, final_dir)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
        return manifest
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def discover_subjects(raw_root, requested_subjects):
    if requested_subjects:
        return [str(subject) for subject in requested_subjects]
    return sorted(
        path.name for path in raw_root.iterdir() if path.is_dir() and path.name.isdigit()
    )


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess raw HCP NIfTI data directly into compact ShorePred storage."
    )
    parser.add_argument("--raw_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument(
        "--antipodal_root",
        type=Path,
        default=None,
        help=(
            "Optional dataset root containing precomputed "
            "<subject>/<subject>_antipodal_indices.pt files. When omitted, the "
            "sparse-sampling bank is generated from the subject gradient table."
        ),
    )
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--use_median_b0", action="store_true")
    parser.add_argument("--allow_non_wm_neighbors", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    antipodal_root = (
        args.antipodal_root.resolve() if args.antipodal_root is not None else None
    )
    if raw_root == output_root:
        parser.error("--raw_root and --output_root must be different.")
    output_root.mkdir(parents=True, exist_ok=True)
    subjects = discover_subjects(raw_root, args.subjects)
    if not subjects:
        parser.error("No subjects found.")

    for position, subject_id in enumerate(subjects, start=1):
        if args.skip_existing and (output_root / subject_id).is_dir():
            print(f"[{position}/{len(subjects)}] {subject_id}: already exists, skipped")
            continue
        manifest = preprocess_subject(
            raw_root=raw_root,
            output_root=output_root,
            subject_id=subject_id,
            antipodal_root=antipodal_root,
            use_mean_b0=not args.use_median_b0,
            require_full_wm_neighborhood=not args.allow_non_wm_neighbors,
            overwrite=args.overwrite,
        )
        print(
            f"[{position}/{len(subjects)}] {subject_id}: "
            f"{manifest['unique_signal_voxels']} unique signal voxels"
        )


if __name__ == "__main__":
    main()
