import bisect
import json

import torch
import numpy as np
import os
from glob import glob
from torch.utils.data import Dataset


join = os.path.join

BIG_DELTA = 0.0431
SMALL_DELTA = 0.0106


def diffusion_time(big_delta=BIG_DELTA, small_delta=SMALL_DELTA):
    big_delta = float(big_delta)
    small_delta = float(small_delta)
    if big_delta <= 0 or small_delta <= 0:
        raise ValueError("Diffusion timing values must be positive.")
    if small_delta >= 3.0 * big_delta:
        raise ValueError(
            "Expected small_delta < 3 * big_delta so tau remains positive.")
    return np.float32(big_delta - (small_delta / 3.0))


TAU = diffusion_time()

# The model operates on a single volumetric 3x3x3 neighborhood around each
# center voxel. These mirror preprocess.common and define the on-disk filenames.
SPATIAL_DIM = 3
SPATIAL_SHAPE = (3, 3, 3)
SPATIAL_TEXT = "3x3x3"
CENTER_INDEX = 13  # flat index of the center voxel within the 27-voxel patch


class BaseDatasetFinalMMapNeighbour(Dataset):
    """
    Shape notation used below:
      V: voxels in one subject, G: gradients (normally 271), C: SHORE coefficients (50)
      S: spatial neighborhood, (3, 3, 3)
      K: number of samples requested by __getitems__
    """

    def __init__(
        self,
        root_dir,
        mode="train",
        patient_list="whole",
        shuffle=False,
        rotate_bvecs=False,
        rand_bvec_rotate=0,
        drop_signals=False,
        center_only=False,
        whole_brain=False,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.mode = mode
        self.shuffle = shuffle
        self.rotate_bvecs = rotate_bvecs
        self.rand_bvec_rotate = rand_bvec_rotate
        self.drop_signals = drop_signals
        self.bval_max = 3010.0
        self.tau = TAU
        self.spatial_dim = SPATIAL_DIM
        self.spatial_text = SPATIAL_TEXT
        self.center_only = center_only
        # HCP acquisition: 3 shells x 90 diffusion-weighted directions, plus one
        # synthetic b0 entry at gradient index 0.
        self.MAX_GRADIENTS_SIZE = 271
        self.whole_brain = whole_brain
        self.patient_list = patient_list
        self.shore_coeff_text = "shore_coeffs"

        available_subject_ids = sorted(
            os.path.basename(d)
            for d in glob(join(root_dir, "*"))
            if os.path.isdir(d)
        )
        self.subject_ids = self._subject_split(available_subject_ids, mode)

        self.shore_mu, self.shore_std = self._load_shore_normalization_stats()

        self.subject_data = []
        self.cum_lengths = [0]
        self._mmap_cache = {}

        for subject_idx, subject_id in enumerate(self.subject_ids):
            subject_dir = join(root_dir, subject_id)

            meta_data = np.load(
                join(subject_dir, f"{subject_id}_meta.npz"), allow_pickle=True)

            shore_phi_matrix = np.load(
                join(subject_dir, f"{subject_id}_shore_matrix.npy")
            ).astype(np.float32)[:self.MAX_GRADIENTS_SIZE]  # (G, C)

            bvec = self._normalize_bvecs(
                meta_data["bvecs"],
                meta_data["bvals"],
                b0_threshold=50.0,
            )  # (G, 3)
            bval = np.asarray(meta_data["bvals"], dtype=np.float32)  # (G,)

            bval_normalized = (bval / self.bval_max).astype(np.float32)  # (G,)
            q_scale = np.sqrt(np.maximum(
                bval_normalized, 0.0)).astype(np.float32)  # (G,)
            # q_scale[:, None]: (G,) -> (G, 1), broadcast against bvec: (G, 3).
            q_direction = (q_scale[:, None] *
                           bvec).astype(np.float32)  # (G, 3)

            antipodal_indices = torch.load(
                join(subject_dir, f"{subject_id}_antipodal_indices.pt"), weights_only=False, map_location="cpu"
            )

            coords_path = join(
                subject_dir, f"{subject_id}_coords_{self.spatial_text}.npy")
            coords_in_ram = np.load(coords_path).astype(np.float32)  # (V, 3)

            n_voxels = int(coords_in_ram.shape[0])

            self.subject_data.append(
                {
                    "subject_name": subject_id,
                    "n_voxels": n_voxels,
                    "shore_coeff_path": join(subject_dir, f"{subject_id}_{self.shore_coeff_text}_{self.spatial_text}.npy"),
                    "norm_sig_path": join(subject_dir, f"{subject_id}_signals_{self.spatial_text}.npy"),
                    # coords_path if os.path.exists(coords_path) else None,
                    "coords_path": None,
                    "coords_in_ram": coords_in_ram,
                    "shore_phi_matrix": torch.from_numpy(shore_phi_matrix),
                    "bval": torch.from_numpy(bval),
                    "bval_normalized": torch.from_numpy(bval_normalized),
                    "bvec": torch.from_numpy(bvec),
                    "q_direction": torch.from_numpy(q_direction),
                    "antipodal_indices": antipodal_indices,
                }
            )

            self.cum_lengths.append(self.cum_lengths[-1] + n_voxels)

        self.mask_template = torch.ones(
            self.MAX_GRADIENTS_SIZE, dtype=torch.bool)  # (G,)
        self.candidate_n_gradients = [5, 10, 15, 20, 25, 30, 40, 50]
        self.force_shells = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mmap_cache"] = {}
        return state

    def _load_shore_normalization_stats(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        split_name = os.path.splitext(
            os.path.basename(self._subject_split_path())
        )[0]
        # Every experiment shares one normalization contract: statistics are
        # always the rotation-aware ones, regardless of whether random rotation
        # augmentation is enabled for a given run.
        stats_path = join(
            repo_root,
            "normalization_stats",
            f"{split_name}_shore_coeff_stats_rotation_aware_{self.spatial_text}.npz",
        )

        if not os.path.exists(stats_path):
            raise FileNotFoundError(
                f"SHORE normalization statistics not found: {stats_path}\n"
                "The repository ships statistics for the checked-in HCP100 split. "
                "For a different subject split, generate them first with:\n"
                f"  python analysis/compute_cohort_shore_norm.py "
                f"--data_path <compact_data_root> "
                f"--patient_list {self.patient_list}"
            )

        with np.load(stats_path) as stats:
            scale_key = "shore_std" if "shore_std" in stats.files else "shore_scale"
            missing = {"shore_mu", scale_key} - set(stats.files)
            if missing:
                raise ValueError(
                    f"{stats_path} is missing normalization array(s): {sorted(missing)}"
                )
            shore_mu = np.asarray(stats["shore_mu"], dtype=np.float32)
            shore_std = np.asarray(stats[scale_key], dtype=np.float32)

        expected_shape = (50,)
        if shore_mu.shape != expected_shape or shore_std.shape != expected_shape:
            raise ValueError(
                f"{stats_path} must contain shore_mu and shore_std with shape "
                f"{expected_shape}; got {shore_mu.shape} and {shore_std.shape}."
            )
        if not np.isfinite(shore_mu).all() or not np.isfinite(shore_std).all():
            raise ValueError(
                f"{stats_path} contains non-finite SHORE normalization values."
            )
        if np.any(shore_std <= 0):
            raise ValueError(
                f"{stats_path} contains non-positive shore_std values."
            )

        return (
            torch.from_numpy(shore_mu.copy()),
            torch.from_numpy(shore_std.copy()),
        )

    def _get_subject_memmaps(self, subject_idx):
        if subject_idx not in self._mmap_cache:
            info = self.subject_data[subject_idx]

            cache = {
                # shore_coeffs: (V, C), norm_sigs: (V, *S, G)
                "shore_coeffs": np.load(info["shore_coeff_path"], mmap_mode="r"),
                "norm_sigs": np.load(info["norm_sig_path"], mmap_mode="r"),
            }

            if info["coords_path"] is not None:
                cache["coords"] = np.load(info["coords_path"], mmap_mode="r")

            self._mmap_cache[subject_idx] = cache

        return self._mmap_cache[subject_idx]

    def _load_norm_sig(self, norm_sig_mmap, local_idx):
        if self.center_only:
            # Select the spatial center: (V, *S, G) -> (G,).
            return np.asarray(
                norm_sig_mmap[self._center_norm_sig_index(local_idx)],
                dtype=np.float32,
            )

        # Select one voxel neighborhood: (V, *S, G) -> (*S, G).
        return np.asarray(norm_sig_mmap[local_idx], dtype=np.float32)

    def _load_norm_sig_batch(self, norm_sig_mmap, local_indices):
        if self.center_only:
            # (V, 3, 3, 3, G) -> (K, G)
            return np.asarray(
                norm_sig_mmap[local_indices, 1, 1, 1, :],
                dtype=np.float32,
            )

        # (V, *S, G) -> (K, *S, G)
        return np.asarray(norm_sig_mmap[local_indices], dtype=np.float32)

    def _center_norm_sig_index(self, local_idx):
        return (local_idx, 1, 1, 1, slice(None))

    def _locate_index(self, idx):
        subject_idx = bisect.bisect_right(self.cum_lengths, idx) - 1
        local_idx = idx - self.cum_lengths[subject_idx]
        return subject_idx, local_idx

    def __len__(self):
        return self.cum_lengths[-1]

    def __getitem__(self, idx):
        subject_idx, local_idx = self._locate_index(idx)
        subject = self.subject_data[subject_idx]
        mmaps = self._get_subject_memmaps(subject_idx)

        return self._build_item(
            subject,
            # (V, C) -> (C,), (V, *S, G) -> (*S, G), (V, 3) -> (3,)
            np.asarray(mmaps["shore_coeffs"][local_idx], dtype=np.float32),
            self._load_norm_sig(mmaps["norm_sigs"], local_idx),
            self._load_coord(subject, mmaps, local_idx),
        )

    def __getitems__(self, indices):
        if not indices:
            return []

        grouped_indices = {}
        for output_pos, idx in enumerate(indices):
            subject_idx, local_idx = self._locate_index(idx)
            grouped_indices.setdefault(subject_idx, []).append(
                (output_pos, local_idx)
            )

        items = [None] * len(indices)
        for subject_idx, positions_and_indices in grouped_indices.items():
            subject = self.subject_data[subject_idx]
            mmaps = self._get_subject_memmaps(subject_idx)

            positions_and_indices.sort(key=lambda pair: pair[1])
            output_positions = [pair[0] for pair in positions_and_indices]
            local_indices = np.asarray(
                [pair[1] for pair in positions_and_indices],
                dtype=np.int64,
            )

            shore_coeffs = np.asarray(
                mmaps["shore_coeffs"][local_indices],
                dtype=np.float32,
            )  # (K_subject, C)
            norm_sigs = self._load_norm_sig_batch(
                mmaps["norm_sigs"], local_indices
            )  # (K_subject, *S, G) or center-only (K_subject, G)
            coords = self._load_coord_batch(
                subject, mmaps, local_indices
            )  # (K_subject, 3)

            for batch_pos, output_pos in enumerate(output_positions):
                items[output_pos] = (
                    subject,
                    shore_coeffs[batch_pos],
                    norm_sigs[batch_pos],
                    coords[batch_pos],
                )

        return [self._build_item(*item) for item in items]

    def _load_coord(self, subject, mmaps, local_idx):
        if subject["coords_path"] is not None:
            return np.asarray(mmaps["coords"][local_idx], dtype=np.float32)
        return subject["coords_in_ram"][local_idx]

    def _load_coord_batch(self, subject, mmaps, local_indices):
        if subject["coords_path"] is not None:
            return np.asarray(mmaps["coords"][local_indices], dtype=np.float32)
        return subject["coords_in_ram"][local_indices]

    def _build_item(self, subject, shore_coeff_np, norm_sig_np, coord_np):
        shore_coeff = torch.from_numpy(shore_coeff_np.copy())  # (C,)
        shore_coeff_norm = self._normalize_shore_coeffs(shore_coeff)  # (C,)
        norm_sig = torch.from_numpy(norm_sig_np.copy())  # (*S, G) or (G,)
        coord = torch.from_numpy(
            np.asarray(coord_np, dtype=np.float32).copy()
        )  # (3,)

        bval = subject["bval"]  # (G,)
        bval_normalized = subject["bval_normalized"]  # (G,)
        bvec = subject["bvec"]  # (G, 3)
        shore_phi_matrix = subject["shore_phi_matrix"]  # (G, C)
        q_direction = subject["q_direction"]  # (G, 3)
        name = subject["subject_name"]

        augmented_bvecs = False
        mask = self.mask_template  # (G,)

        if self.mode == "train" and self.rotate_bvecs and np.random.rand() < self.rand_bvec_rotate:
            bvec_np = self._rotate_bvecs_batch(bvec.numpy())
            bvec = torch.from_numpy(bvec_np.astype(np.float32))  # (G, 3)
            # bval: (G,) -> unsqueeze(1): (G, 1), then broadcast with (G, 3).
            q_direction = torch.sqrt(torch.clamp(
                bval / self.bval_max, min=0)).unsqueeze(1) * bvec  # (G, 3)
            augmented_bvecs = True

        if self.drop_signals:
            mask = self._get_mask_with_drop(
                subject["antipodal_indices"], self.force_shells)

        if self.mode == "train" and self.shuffle:
            perm = torch.randperm(norm_sig.shape[-1])  # (G,)
            # Apply the same gradient-axis permutation to every gradient field.
            norm_sig = torch.index_select(norm_sig, -1, perm)
            bval = torch.index_select(bval, 0, perm)
            bval_normalized = torch.index_select(bval_normalized, 0, perm)
            bvec = torch.index_select(bvec, 0, perm)
            shore_phi_matrix = torch.index_select(shore_phi_matrix, 0, perm)
            q_direction = torch.index_select(q_direction, 0, perm)
            mask = torch.index_select(mask, 0, perm)

        # DataLoader adds the leading batch axis B to every tensor below.
        # Full spatial norm_sig becomes (B, *S, G, 1); center-only becomes (B, G, 1).
        return {
            "shore_coeff": shore_coeff,
            "shore_coeff_norm": shore_coeff_norm,
            "shore_phi_matrix": shore_phi_matrix,
            # Add a feature/channel axis: (*S, G) -> (*S, G, 1), or (G,) -> (G, 1).
            "norm_sig": norm_sig.unsqueeze(-1),
            # Add a feature/channel axis: (G,) -> (G, 1).
            "bval": bval.unsqueeze(1),
            "bval_normalized": bval_normalized.unsqueeze(1),
            "bvec": bvec,  # (G, 3), batched: (B, G, 3)
            "coord": coord,  # (3,), batched: (B, 3)
            "q_direction": q_direction,  # (G, 3), batched: (B, G, 3)
            "augmented_bvecs": augmented_bvecs,
            "mask": mask,  # (G,), batched: (B, G)
            "subject_name": name,
        }

    def _get_mask_with_drop(self, antipodal_indices, force_shells=None):
        if force_shells is None:
            available_shells = [1000, 2000, 3000]
            n_shells_to_keep = int(torch.randint(
                1, len(available_shells) + 1, (1,)).item())

            shell_order = torch.randperm(len(available_shells))
            chosen_shells = [available_shells[i]
                             for i in shell_order[:n_shells_to_keep].tolist()]
        else:
            chosen_shells = force_shells

        mask = torch.zeros_like(self.mask_template, dtype=torch.bool)
        keep = []
        for shell in chosen_shells:
            # randomly select how many gradients to keep for this shell
            n_to_keep = self.candidate_n_gradients[int(
                torch.randint(len(self.candidate_n_gradients), (1,)).item())]
            # randomly select a set of gradients to keep for this shell using the antipodal sampling method
            subsets = antipodal_indices[shell][n_to_keep]
            set_idx = int(torch.randint(len(subsets), (1,)).item())

            global_idx = subsets[set_idx]
            keep.append(global_idx)

        # always keep the b0 signal
        keep.append(torch.tensor([0], dtype=torch.int32))
        keep = torch.concat(keep)
        # set the selected gradients to True in the mask, which means we will keep these signals during training
        mask[keep] = True
        return mask

    def _get_shell_indices(self, bval, shell, tol=50):
        bval = np.asarray(bval).reshape(-1)
        return np.where(np.abs(bval - shell) <= tol)[0]

    def _rotate_bvecs_batch(self, bvec):
        """
        Rotate a batch of b-vectors using a random quaternion-based rotation matrix.

        This method generates a random 3D rotation via a uniformly sampled quaternion
        and applies it to the input b-vectors through matrix multiplication.

        Args:
            bvec (array-like): Input b-vectors of shape (..., 3) to be rotated.

        Returns:
            np.ndarray: Rotated b-vectors with the same shape and dtype as input.
                        The rotation is applied via matrix multiplication (bvec @ R.T).

        Notes:
            - The random quaternion is generated using uniform sampling in the unit cube.
            - The rotation matrix R is constructed from the quaternion components.
            - The dtype is preserved from the input if it's a floating-point type,
              otherwise defaults to np.float64.
            - The method creates a new rotated copy; the original bvec is not modified
              (though the input array itself is not copied unless the dtype conversion occurs).
        """
        bvec = np.asarray(bvec)

        u, v, w = np.random.rand(3)
        s1 = np.sqrt(1.0 - u)
        s2 = np.sqrt(u)
        t1 = 2.0 * np.pi * v
        t2 = 2.0 * np.pi * w

        qx = s1 * np.sin(t1)
        qy = s1 * np.cos(t1)
        qz = s2 * np.sin(t2)
        qw = s2 * np.cos(t2)

        R = np.array([
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy -
                                                     qz * qw),       2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw),       1.0 - 2.0 *
             (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw),       2.0 * (qy * qz + qx * qw),
             1.0 - 2.0 * (qx * qx + qy * qy)],
        ], dtype=bvec.dtype if np.issubdtype(bvec.dtype, np.floating) else np.float64)

        return bvec @ R.T

    def _subject_split(self, subject_ids, mode):
        """
        Select subject IDs for training, validation, or testing from a JSON split file.

        Args:
            subject_ids (list): List of subject IDs available under root_dir.
            mode (str): One of 'train', 'val', or 'test'.
        Returns:
            list: List of subject IDs for the specified mode.
        """
        split = self._load_subject_split()
        if mode not in split:
            raise ValueError(
                "Mode should be one of 'train', 'val', or 'test'.")

        selected_subject_ids = [str(subject_id) for subject_id in split[mode]]

        # Fail loudly rather than silently training on fewer subjects than the
        # split declares.
        available = set(subject_ids)
        missing = [s for s in selected_subject_ids if s not in available]
        if missing:
            raise ValueError(
                f"{len(missing)} subject(s) from the {mode!r} split are missing "
                f"under {self.root_dir}: {missing[:10]}"
                f"{' ...' if len(missing) > 10 else ''}"
            )

        return selected_subject_ids

    def _load_subject_split(self):
        split_path = self._subject_split_path()
        with open(split_path, "r") as f:
            split = json.load(f)

        required_modes = {"train", "val", "test"}
        missing_modes = required_modes - set(split)
        if missing_modes:
            raise ValueError(
                f"{split_path} is missing split key(s): {sorted(missing_modes)}")

        return split

    def _subject_split_path(self):
        if self.patient_list == "whole":
            repo_root = os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))
            return join(repo_root, "whole_subject_list.json")

        return os.path.abspath(self.patient_list)

    def _normalize_bvecs(self, bvecs, bvals, b0_threshold=50.0):
        bvecs = bvecs.astype(np.float32, copy=True)
        is_b0 = bvals < b0_threshold
        n = np.linalg.norm(bvecs, axis=-1, keepdims=True)
        n = np.maximum(n, 1e-8)
        bvecs[~is_b0] /= n[~is_b0]
        bvecs[is_b0] = 0.0
        return bvecs

    def _normalize_shore_coeffs(self, shore_coeff):
        return (shore_coeff - self.shore_mu) / self.shore_std

    def _denormalize_shore_coeffs(self, shore_coeff_norm):
        return shore_coeff_norm * self.shore_std + self.shore_mu
