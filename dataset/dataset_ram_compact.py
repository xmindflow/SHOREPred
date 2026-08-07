import logging

import numpy as np
from tqdm.auto import tqdm

from .dataset_mmap_compact import BaseDatasetFinalMMapCompactNeighbour


class BaseDatasetFinalRAMCompactNeighbour(BaseDatasetFinalMMapCompactNeighbour):
    """Compact neighbor dataset with all sample arrays for one split in RAM."""

    def __init__(self, *args, **kwargs):
        show_progress = kwargs.pop("show_progress", True)
        mode = kwargs.get("mode", args[1] if len(args) > 1 else "train")
        super().__init__(*args, **kwargs)

        self._ram_cache = {}
        total_bytes = 0
        split_name = {
            "train": "training",
            "val": "validation",
            "test": "test",
        }.get(mode, mode)
        subjects = tqdm(
            enumerate(self.subject_data),
            total=len(self.subject_data),
            desc=f"Loading {split_name} data into RAM",
            unit="subject",
            disable=not show_progress,
        )
        for subject_idx, info in subjects:
            cache = {
                "shore_coeffs": np.load(info["shore_coeff_path"]).astype(
                    np.float32, copy=False
                ),
                "norm_sigs": (
                    np.load(info["unique_signal_path"]).astype(
                        np.float32, copy=False
                    ),
                    np.load(info["patch_indices_path"]).astype(
                        np.int32, copy=False
                    ),
                ),
            }
            self._ram_cache[subject_idx] = cache
            total_bytes += cache["shore_coeffs"].nbytes
            total_bytes += cache["norm_sigs"][0].nbytes
            total_bytes += cache["norm_sigs"][1].nbytes
            subjects.set_postfix(
                subject=info["subject_name"],
                loaded_gib=f"{total_bytes / (1024 ** 3):.2f}",
            )

        self.ram_cache_bytes = total_bytes
        logging.info(
            "Loaded compact %s sample arrays into RAM: %.2f GiB",
            split_name,
            total_bytes / (1024 ** 3),
        )

    def __getstate__(self):
        state = super().__getstate__()
        state["_ram_cache"] = self._ram_cache
        return state

    def _get_subject_memmaps(self, subject_idx):
        return self._ram_cache[subject_idx]
