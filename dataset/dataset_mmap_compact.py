import os

import numpy as np

from .dataset_mmap import (
    CENTER_INDEX,
    SPATIAL_SHAPE,
    BaseDatasetFinalMMapNeighbour,
)


join = os.path.join


class BaseDatasetFinalMMapCompactNeighbour(BaseDatasetFinalMMapNeighbour):
    """Memory-mapped dataset backed by unique signal voxels and patch-index maps."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for subject in self.subject_data:
            subject_id = subject["subject_name"]
            subject_dir = join(self.root_dir, subject_id)
            subject["unique_signal_path"] = join(
                subject_dir, f"{subject_id}_signals_unique.npy"
            )
            subject["patch_indices_path"] = join(
                subject_dir, f"{subject_id}_patch_indices_{self.spatial_text}.npy"
            )

    def _get_subject_memmaps(self, subject_idx):
        if subject_idx not in self._mmap_cache:
            info = self.subject_data[subject_idx]
            self._mmap_cache[subject_idx] = {
                "shore_coeffs": np.load(info["shore_coeff_path"], mmap_mode="r"),
                "norm_sigs": (
                    np.load(info["unique_signal_path"], mmap_mode="r"),
                    np.load(info["patch_indices_path"], mmap_mode="r"),
                ),
            }
        return self._mmap_cache[subject_idx]

    def _load_norm_sig(self, compact_mmaps, local_idx):
        unique_signals, patch_indices = compact_mmaps
        indices = patch_indices[local_idx]
        if self.center_only:
            return np.asarray(unique_signals[indices[CENTER_INDEX]], dtype=np.float32)

        return np.asarray(unique_signals[indices], dtype=np.float32).reshape(
            *SPATIAL_SHAPE, unique_signals.shape[-1]
        )

    def _load_norm_sig_batch(self, compact_mmaps, local_indices):
        unique_signals, patch_indices = compact_mmaps
        indices = patch_indices[local_indices]
        if self.center_only:
            return np.asarray(
                unique_signals[indices[:, CENTER_INDEX]], dtype=np.float32
            )

        return np.asarray(unique_signals[indices], dtype=np.float32).reshape(
            len(local_indices), *SPATIAL_SHAPE, unique_signals.shape[-1]
        )
