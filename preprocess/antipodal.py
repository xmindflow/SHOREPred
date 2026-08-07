#!/usr/bin/env python3
"""Build the antipodal sparse-sampling index bank used to simulate sparse protocols.

Training and evaluation both simulate a reduced acquisition by keeping only a
subset of the measured gradients in each shell. As described in the paper, the
retained directions are selected from antipodal groups so that a subset of size
``k`` still covers the sphere with approximately balanced angular coverage,
rather than clustering in one hemisphere or one lobe.

For every shell and every retained-gradient budget, this script enumerates one
greedy repulsion (farthest-point) subset per possible seed direction and keeps
the distinct results. The procedure is fully deterministic: no random numbers
are drawn, so the bank depends only on the subject gradient table. The dataset
then draws one subset uniformly at random per sample, which makes mask sampling
cheap at training time and keeps the mask distribution identical across methods
and runs.

Output format, saved as ``<subject_id>_antipodal_indices.pt``::

    {shell: {n_keep: [IntTensor(n_keep), ...]}}

Indices are global gradient indices into the length-``G`` gradient axis of the
preprocessed subject, where index 0 is the synthetic b0 entry.

Selection method
----------------
Distances are angular distances on the projective sphere,
``d(a, b) = arccos(|a . b|)``, so a direction and its antipode are treated as
the same measurement axis. Starting from a seed direction, each subset is grown
by repeatedly appending the direction whose minimum angular distance to the
already-selected set is largest. Sweeping the seed over every direction in the
shell yields a bank of distinct, well-spread subsets.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

try:
    from preprocess.common import (
        B_TOL,
        CANDIDATE_N_GRADIENTS,
        SHELLS,
        get_shell_indices,
        normalize_bvecs,
    )
except ModuleNotFoundError:  # allow running the file directly
    from common import (
        B_TOL,
        CANDIDATE_N_GRADIENTS,
        SHELLS,
        get_shell_indices,
        normalize_bvecs,
    )


def pairwise_angular_distance(A, B=None, antipodal=True):
    """Return the pairwise angular distance matrix in radians.

    ``A`` is (N, 3) and ``B`` is (M, 3) or None. Both must hold unit vectors.
    With ``antipodal=True`` the cosine similarity is folded to its magnitude,
    so ``g`` and ``-g`` are at distance zero.
    """
    B = A if B is None else B

    cos_sim = np.dot(A, B.T)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)

    if antipodal:
        cos_sim = np.abs(cos_sim)

    return np.arccos(cos_sim)


def repulsive_sample(idx_seed, num_to_keep, shell_bvecs, distance_matrix=None):
    """Greedy farthest-point sampling on the unit sphere.

    Args:
        idx_seed: index within ``shell_bvecs`` to start from.
        num_to_keep: number of gradients to keep.
        shell_bvecs: (N, 3) unit gradients of one shell.
        distance_matrix: optional precomputed (N, N) antipodal angular
            distances, to avoid recomputing it for every seed and budget.

    Returns:
        Indices into ``shell_bvecs``, in selection order.
    """
    n = len(shell_bvecs)

    if num_to_keep >= n:
        return np.arange(n, dtype=np.int64)
    if num_to_keep <= 0:
        return np.array([], dtype=np.int64)

    dmat = (
        pairwise_angular_distance(shell_bvecs, shell_bvecs, antipodal=True)
        if distance_matrix is None
        else distance_matrix
    )

    selected = [int(idx_seed)]
    min_dist_to_selected = dmat[idx_seed].copy()

    for _ in range(1, num_to_keep):
        min_dist_to_selected[selected] = -1.0
        next_idx = int(np.argmax(min_dist_to_selected))
        selected.append(next_idx)
        min_dist_to_selected = np.minimum(min_dist_to_selected, dmat[next_idx])

    return np.array(selected, dtype=np.int64)


def build_antipodal_indices(
    bvals,
    bvecs,
    shells=SHELLS,
    candidate_n_gradients=CANDIDATE_N_GRADIENTS,
    tol=B_TOL,
):
    """Build the ``{shell: {n_keep: [IntTensor, ...]}}`` sparse-sampling bank.

    One repulsion subset is generated per seed direction, and duplicates are
    removed by comparing subsets as unordered index sets.
    """
    bvals = np.asarray(bvals).reshape(-1)
    # Already-unit gradient tables are unchanged by this call.
    bvecs = normalize_bvecs(np.asarray(bvecs), bvals).astype(np.float64)

    bank = {}
    for shell in shells:
        shell_indices = get_shell_indices(bvals, shell, tol=tol)  # global indices
        if len(shell_indices) == 0:
            raise ValueError(f"No measurements found for shell b = {shell}.")

        shell_bvecs = bvecs[shell_indices]  # (S, 3)
        distance_matrix = pairwise_angular_distance(
            shell_bvecs, shell_bvecs, antipodal=True
        )

        per_shell = {}
        for num_to_keep in candidate_n_gradients:
            subsets = []
            seen = set()
            for seed in range(len(shell_bvecs)):
                keep_local_idx = repulsive_sample(
                    seed, num_to_keep, shell_bvecs, distance_matrix
                )
                keep_global_idx = shell_indices[keep_local_idx]
                key = frozenset(keep_global_idx.tolist())
                if key in seen:
                    continue
                seen.add(key)
                subsets.append(
                    torch.from_numpy(np.asarray(keep_global_idx)).to(torch.int32)
                )
            per_shell[int(num_to_keep)] = subsets
        bank[int(shell)] = per_shell

    return bank


def load_gradient_table(meta_path):
    """Read the final ``bvals`` / ``bvecs`` arrays from a preprocessed subject."""
    with np.load(meta_path, allow_pickle=True) as meta:
        return np.asarray(meta["bvals"]), np.asarray(meta["bvecs"])


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Precompute antipodal sparse-sampling index banks for preprocessed "
            "subjects."
        )
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        required=True,
        help="Root containing <subject>/<subject>_meta.npz directories.",
    )
    parser.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        help="Subset of subject IDs. Defaults to every subject directory found.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing antipodal index files.",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    subjects = args.subjects or sorted(
        path.name for path in data_root.iterdir() if path.is_dir()
    )
    if not subjects:
        parser.error(f"No subject directories found under {data_root}.")

    for position, subject_id in enumerate(subjects, start=1):
        subject_dir = data_root / subject_id
        output_path = subject_dir / f"{subject_id}_antipodal_indices.pt"
        if output_path.exists() and not args.overwrite:
            print(f"[{position}/{len(subjects)}] {subject_id}: exists, skipped")
            continue

        bvals, bvecs = load_gradient_table(subject_dir / f"{subject_id}_meta.npz")
        bank = build_antipodal_indices(bvals, bvecs)
        torch.save(bank, output_path)
        n_total = sum(
            len(subsets) for shell in bank.values() for subsets in shell.values()
        )
        print(f"[{position}/{len(subjects)}] {subject_id}: {n_total} subsets written")


if __name__ == "__main__":
    main()
