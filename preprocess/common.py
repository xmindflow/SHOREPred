"""Shared constants and helpers for HCP preprocessing.

Shape notation used throughout the preprocessing code:
    X, Y, Z : image spatial dimensions
    N       : raw DWI volumes
    B       : raw b0 volumes
    D       : non-b0 diffusion volumes
    G       : final gradients after prepending one synthetic b0, so G = D + 1
    V       : valid 3x3x3 patch centers
    C       : radial-order-6 SHORE coefficients, 50
"""

import numpy as np

# b-value tolerance used when assigning a measurement to a shell.
B_TOL = 50.0

# HCP pulsed-gradient spin-echo timings, in seconds.
BIG_DELTA = 0.0431
SMALL_DELTA = 0.0106

# Floor applied to the b0 signal before normalization.
EPS = 1e-6

# SHORE fitting parameters used for the dense supervision targets.
SHORE_RADIAL_ORDER = 6
SHORE_ZETA = 700
SHORE_LAMBDA_N = 1e-8
SHORE_LAMBDA_L = 1e-8

# Nonzero shells of the HCP acquisition, in s/mm^2.
SHELLS = (1000, 2000, 3000)

# Retained-gradient budgets evaluated in the paper.
CANDIDATE_N_GRADIENTS = (5, 10, 15, 20, 25, 30, 40, 50)


# The model operates on a single volumetric 3x3x3 neighborhood around each
# center voxel.
SPATIAL_TEXT = "3x3x3"
SPATIAL_SHAPE = (3, 3, 3)
NEIGHBOR_OFFSETS = np.array(
    [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)],
    dtype=np.int16,
)
CENTER_INDEX = 13  # position of the (0, 0, 0) offset in NEIGHBOR_OFFSETS


def normalize_bvecs(bvecs, bvals, b0_threshold=50.0):
    """Return unit-norm gradient directions, with b0 directions zeroed."""
    bvecs = np.asarray(bvecs).astype(np.float32, copy=True)  # (N, 3)
    is_b0 = np.asarray(bvals) < b0_threshold  # (N,)
    norms = np.linalg.norm(bvecs, axis=1, keepdims=True)  # (N, 1)
    norms = np.maximum(norms, 1e-8)
    bvecs[~is_b0] /= norms[~is_b0]
    bvecs[is_b0] = 0.0
    return bvecs


def get_patch_center_coords(wm_mask, require_full_wm_neighborhood=True):
    """Return valid center coordinates for volumetric 3x3x3 patches.

    Centers are always inside ``wm_mask`` and far enough from image boundaries
    for the patch. When ``require_full_wm_neighborhood`` is true, every voxel in
    the 3x3x3 patch must also be inside ``wm_mask``.
    """
    wm_mask = np.asarray(wm_mask, dtype=bool)  # (X, Y, Z)
    if wm_mask.ndim != 3:
        raise ValueError(f"wm_mask must be 3D, got shape {wm_mask.shape}.")

    valid = np.zeros_like(wm_mask)  # (X, Y, Z)

    if require_full_wm_neighborhood:
        if all(size >= 3 for size in wm_mask.shape):
            volume_windows = np.lib.stride_tricks.sliding_window_view(
                wm_mask, (3, 3, 3)
            )  # (X - 2, Y - 2, Z - 2, 3, 3, 3)
            valid[1:-1, 1:-1, 1:-1] = volume_windows.all(axis=(-3, -2, -1))
    else:
        valid[1:-1, 1:-1, 1:-1] = wm_mask[1:-1, 1:-1, 1:-1]

    return np.argwhere(valid).astype(np.int16)  # (V, 3)


def get_shell_indices(bvals, target_b, tol=B_TOL):
    """Return indices of measurements belonging to the shell at ``target_b``."""
    bvals = np.asarray(bvals).reshape(-1)
    return np.where(np.abs(bvals - float(target_b)) <= tol)[0]
