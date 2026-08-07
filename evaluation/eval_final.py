from monai.metrics import MSEMetric, MAEMetric, RMSEMetric, PSNRMetric
import numpy as np
from tqdm.auto import tqdm
import torch
import torch.nn.functional as F
from monai.data import DataLoader
import logging
from contextlib import nullcontext
import itertools
import math
import time

from losses.shore_matrix_pytorch import shore_matrix_torch


HIGH_SIGNAL_MSE_THRESHOLD = 10.0


def _synchronize_if_cuda(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _metric_voxel_mask(per_voxel_signal_mse, threshold=HIGH_SIGNAL_MSE_THRESHOLD):
    return per_voxel_signal_mse <= threshold


class NRMSEMetric:
    def __init__(self, eps: float = 1e-8, get_not_nans: bool = False):
        self.eps = float(eps)
        self.get_not_nans = bool(get_not_nans)
        self.reset()

    def reset(self):
        self.sum_metric = 0.0
        self.count = 0

    @torch.no_grad()
    def __call__(self, y_pred: torch.Tensor, y: torch.Tensor):
        if y_pred.shape != y.shape:
            raise ValueError(f"Shape mismatch: {y_pred.shape} vs {y.shape}")

        y_pred = y_pred.float()
        y = y.float()

        b = y.shape[0]
        y_pred = y_pred.reshape(b, -1)
        y = y.reshape(b, -1)

        num = torch.linalg.norm(y_pred - y, dim=1)
        den = torch.linalg.norm(y, dim=1).clamp_min(self.eps)
        values = num / den

        not_nans = ~torch.isnan(values)
        self.sum_metric += values[not_nans].sum().item()
        self.count += not_nans.sum().item()
        return values

    def aggregate(self):
        metric = torch.tensor(0.0) if self.count == 0 else torch.tensor(
            self.sum_metric / self.count)
        # if self.get_not_nans:
        #     return metric, torch.tensor(self.count)
        return metric


class NMSEMetric:
    def __init__(self, eps: float = 1e-8, get_not_nans: bool = False):
        self.eps = float(eps)
        self.get_not_nans = bool(get_not_nans)
        self.reset()

    def reset(self):
        self.sum_metric = 0.0
        self.count = 0

    @torch.no_grad()
    def __call__(self, y_pred: torch.Tensor, y: torch.Tensor):
        if y_pred.shape != y.shape:
            raise ValueError(f"Shape mismatch: {y_pred.shape} vs {y.shape}")

        y_pred = y_pred.float()
        y = y.float()

        b = y.shape[0]
        y_pred = y_pred.reshape(b, -1)
        y = y.reshape(b, -1)

        num = torch.sum((y_pred - y) ** 2, dim=1)
        den = torch.sum(y ** 2, dim=1).clamp_min(self.eps)
        values = num / den

        not_nans = ~torch.isnan(values)
        self.sum_metric += values[not_nans].sum().item()
        self.count += not_nans.sum().item()
        return values

    def aggregate(self):
        metric = torch.tensor(0.0) if self.count == 0 else torch.tensor(
            self.sum_metric / self.count)
        # if self.get_not_nans:
        #     return metric, torch.tensor(self.count)
        return metric


def _create_shore_metrics():
    return {
        "MSE": MSEMetric(),
        "MAE": MAEMetric(),
        "RMSE": RMSEMetric(),
        "NMSE": NMSEMetric(),
        "NRMSE": NRMSEMetric(),
    }


def _create_signal_metrics():
    return {
        "MSE": MSEMetric(),
        "MAE": MAEMetric(),
        "RMSE": RMSEMetric(),
        "PSNR": PSNRMetric(1.0),
        "NRMSE": NRMSEMetric(),
        "NMSE": NMSEMetric(),
    }


class PatientMetricAccumulator:
    def __init__(self, subject_ids=()):
        self.signal_metrics = {}
        self.shore_metrics = {}
        self.counts = {}
        for subject_id in subject_ids:
            self._ensure_subject(subject_id)

    def _ensure_subject(self, subject_id):
        subject_id = str(subject_id)
        if subject_id not in self.counts:
            self.counts[subject_id] = {
                "valid_voxels": 0,
                "excluded_voxels": 0,
            }
            self.signal_metrics[subject_id] = _create_signal_metrics()
            self.shore_metrics[subject_id] = _create_shore_metrics()
        return subject_id

    def update_counts(self, subject_names, valid_voxels):
        valid_values = valid_voxels.detach().cpu().tolist()
        for subject_name, is_valid in zip(subject_names, valid_values):
            subject_id = self._ensure_subject(subject_name)
            count_name = "valid_voxels" if is_valid else "excluded_voxels"
            self.counts[subject_id][count_name] += 1

    def update_metrics(
        self,
        subject_names,
        pred_signals,
        gt_signals,
        pred_shore_coeff,
        gt_shore_coeff,
    ):
        positions_by_subject = {}
        for position, subject_name in enumerate(subject_names):
            subject_id = self._ensure_subject(subject_name)
            positions_by_subject.setdefault(subject_id, []).append(position)

        for subject_id, positions in positions_by_subject.items():
            indices = torch.as_tensor(
                positions, dtype=torch.long, device=pred_signals.device
            )
            patient_pred_signals = pred_signals.index_select(0, indices)
            patient_gt_signals = gt_signals.index_select(0, indices)
            patient_pred_shore = pred_shore_coeff.index_select(0, indices)
            patient_gt_shore = gt_shore_coeff.index_select(0, indices)

            for metric in self.signal_metrics[subject_id].values():
                metric(y_pred=patient_pred_signals, y=patient_gt_signals)
            for metric in self.shore_metrics[subject_id].values():
                metric(y_pred=patient_pred_shore, y=patient_gt_shore)

    def aggregate(self):
        patient_results = {}
        macro_values = {}

        for subject_id, counts in self.counts.items():
            patient_result = dict(counts)
            if counts["valid_voxels"] == 0:
                logging.warning(
                    "Patient %s has zero valid voxels and is excluded from "
                    "patient-macro metrics.",
                    subject_id,
                )
                patient_results[subject_id] = patient_result
                continue

            for suffix, metric_groups in (
                ("signal", self.signal_metrics),
                ("shore", self.shore_metrics),
            ):
                for name, metric in metric_groups[subject_id].items():
                    key = f"{name}_{suffix}"
                    value = metric.aggregate().item()
                    patient_result[key] = value
                    macro_values.setdefault(key, []).append(value)

            patient_results[subject_id] = patient_result

        macro_results = {}
        all_metric_names = [
            *(f"{name}_signal" for name in _create_signal_metrics()),
            *(f"{name}_shore" for name in _create_shore_metrics()),
        ]
        for key in all_metric_names:
            values = macro_values.get(key, [])
            macro_results[f"{key}_patient_macro"] = (
                float(np.mean(values)) if values else 0.0
            )

        return macro_results, patient_results


'''
# class PearsonCorrelationMetric:
#     def __init__(self, eps: float = 1e-8, get_not_nans: bool = False):
#         self.eps = float(eps)
#         self.get_not_nans = bool(get_not_nans)
#         self.reset()

#     def reset(self):
#         self.sum_metric = 0.0
#         self.count = 0

#     @torch.no_grad()
#     def __call__(self, y_pred: torch.Tensor, y: torch.Tensor):
#         if y_pred.shape != y.shape:
#             raise ValueError(f"Shape mismatch: {y_pred.shape} vs {y.shape}")

#         y_pred = y_pred.float()
#         y = y.float()

#         b = y.shape[0]
#         y_pred = y_pred.reshape(b, -1)
#         y = y.reshape(b, -1)

#         y_pred = y_pred - y_pred.mean(dim=1, keepdim=True)
#         y = y - y.mean(dim=1, keepdim=True)

#         num = (y_pred * y).sum(dim=1)
#         den = (
#             torch.sqrt((y_pred ** 2).sum(dim=1).clamp_min(self.eps))
#             * torch.sqrt((y ** 2).sum(dim=1).clamp_min(self.eps))
#         ).clamp_min(self.eps)

#         values = torch.clamp(num / den, -1.0, 1.0)

#         not_nans = ~torch.isnan(values)
#         self.sum_metric += values[not_nans].sum().item()
#         self.count += not_nans.sum().item()
#         return values

#     def aggregate(self):
#         metric = torch.tensor(0.0) if self.count == 0 else torch.tensor(self.sum_metric / self.count)
#         # if self.get_not_nans:
#         #     return metric, torch.tensor(self.count)
#         return metric
'''


def evaluate_model_final(
    dataset, model, device, verbose=True, amp=False, batch_size=64, mode="val",
    use_bval_as_input=True, with_mask=False, dim=None, deterministic_rotation=None,
    num_workers=8,
):
    from utils import build_inputs, batch_to_device, signal_recon_from_shore_coeffs

    effective_dim = None if getattr(dataset, "center_only", False) else dim

    metrics_shore = _create_shore_metrics()
    metrics_signal = _create_signal_metrics()
    patient_metrics = PatientMetricAccumulator(
        getattr(dataset, "subject_ids", ())
    )
    results = {}
    model.eval()
    model = model.to(device)

    std, mu = dataset.shore_std.to(device), dataset.shore_mu.to(device)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if device == "cuda" else False,
        persistent_workers=False,
    )

    for metric in metrics_shore.values():
        metric.reset()

    for metric in metrics_signal.values():
        metric.reset()

    pbar = tqdm(
        total=len(dataloader),
        desc=f"Evaluating {mode}",
        disable=not verbose,
    )
    amp_ctx = torch.autocast("cuda", enabled=True) if amp else nullcontext()
    batch_start_idx = 0
    excluded_voxel_count = 0
    evaluation_start = time.perf_counter()

    with torch.inference_mode():
        for batch in dataloader:
            batch = batch_to_device(batch, device)
            if deterministic_rotation is not None:
                batch = _rotate_evaluation_batch(
                    batch, deterministic_rotation, mu, std
                )
            inputs = build_inputs(batch, use_bval_as_input, effective_dim)

            pred_shore_coeff_normalized: torch.Tensor
            with amp_ctx:
                if with_mask:
                    pred_shore_coeff_normalized = model(inputs, batch["mask"])
                else:
                    pred_shore_coeff_normalized = model(inputs)

            gt_shore_coeff = batch['shore_coeff']
            pred_shore_coeff = pred_shore_coeff_normalized * std + mu

            pred_signals = signal_recon_from_shore_coeffs(
                pred_shore_coeff,
                batch['shore_phi_matrix'],

            )
            gt_signals = _get_gt_signals(batch, effective_dim)
            subject_names = [str(name) for name in batch["subject_name"]]
            batch_start_idx += pred_signals.shape[0]

            if mode == "test":
                # Test data is prevalidated, so avoid the expensive per-voxel
                # error calculation and filtering path entirely.
                valid_voxels = torch.ones(
                    pred_signals.shape[0],
                    dtype=torch.bool,
                    device=pred_signals.device,
                )
                patient_metrics.update_counts(subject_names, valid_voxels)
                valid_subject_names = subject_names
            else:
                per_voxel_signal_mse = F.mse_loss(
                    pred_signals.float(),
                    gt_signals.float(),
                    reduction="none",
                ).reshape(pred_signals.shape[0], -1).mean(dim=1)
                _log_high_mse_voxels(
                    batch=batch,
                    per_voxel_mse=per_voxel_signal_mse,
                    batch_start_idx=batch_start_idx - pred_signals.shape[0],
                    dataset=dataset,
                    threshold=HIGH_SIGNAL_MSE_THRESHOLD,
                )

                valid_voxels = _metric_voxel_mask(per_voxel_signal_mse)
                patient_metrics.update_counts(subject_names, valid_voxels)
                excluded_voxel_count += int((~valid_voxels).sum().item())
                if not valid_voxels.any():
                    pbar.set_postfix(
                        {"Signal MSE": "excluded batch"}, refresh=False)
                    pbar.set_description(
                        f"Evaluating {mode} dataset", refresh=False)
                    pbar.update(1)
                    continue

                valid_positions = torch.nonzero(
                    valid_voxels, as_tuple=True
                )[0].detach().cpu().tolist()
                valid_subject_names = [
                    subject_names[position] for position in valid_positions
                ]
                pred_signals = pred_signals[valid_voxels]
                gt_signals = gt_signals[valid_voxels]
                pred_shore_coeff = pred_shore_coeff[valid_voxels]
                gt_shore_coeff = gt_shore_coeff[valid_voxels]

            patient_metrics.update_metrics(
                valid_subject_names,
                pred_signals,
                gt_signals,
                pred_shore_coeff,
                gt_shore_coeff,
            )

            for key, metric in metrics_signal.items():
                if key == "MSE":
                    current_value = metric(
                        y_pred=pred_signals.float(), y=gt_signals.float())
                else:
                    metric(y_pred=pred_signals, y=gt_signals)

            for metric in metrics_shore.values():
                metric(y_pred=pred_shore_coeff, y=gt_shore_coeff)

            pbar.set_postfix(
                {"Signal MSE": current_value.mean()}, refresh=False)
            pbar.set_description(f"Evaluating {mode} dataset", refresh=False)
            pbar.update(1)

        pbar.close()
        del dataloader
        dataloader = None
        _synchronize_if_cuda(device)

    if excluded_voxel_count:
        logging.warning(
            "Excluded %d voxel(s) with signal MSE above %.1f from %s metrics.",
            excluded_voxel_count,
            HIGH_SIGNAL_MSE_THRESHOLD,
            mode,
        )

    for name, metric in metrics_signal.items():
        metric_value = metric.aggregate().item()
        results[f"{name}_signal"] = metric_value
        logging.info(f"{name} on signal ({mode} dataset): {metric_value}")
        metric.reset()

    for name, metric in metrics_shore.items():
        metric_value = metric.aggregate().item()
        results[f"{name}_shore"] = metric_value
        logging.info(
            f"{name} on shore coefficients ({mode} dataset): {metric_value}")
        metric.reset()

    macro_results, patient_results = patient_metrics.aggregate()
    evaluation_seconds = time.perf_counter() - evaluation_start
    results.update(macro_results)
    results["patient_metrics"] = patient_results
    results["excluded_voxels"] = excluded_voxel_count
    results["evaluated_voxels"] = batch_start_idx
    results["evaluation_seconds"] = evaluation_seconds
    results["evaluation_seconds_per_voxel"] = (
        evaluation_seconds / batch_start_idx if batch_start_idx else 0.0
    )

    logging.info("Evaluation completed")
    return results


def deterministic_rotation_matrices(count, device="cpu", dtype=torch.float32):
    """Return a reproducible set of non-identity 3D rotation matrices."""
    matrices = []
    axes = (
        torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype),
        torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype),
        torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype),
        torch.tensor([1.0, 1.0, 1.0], device=device, dtype=dtype),
    )
    for index in range(count):
        axis = axes[index % len(axes)]
        axis = axis / torch.linalg.norm(axis)
        angle = (index + 1) * math.pi / (count + 1)
        x, y, z = axis.unbind()
        zero = torch.zeros((), device=device, dtype=dtype)
        skew = torch.stack(
            (
                torch.stack((zero, -z, y)),
                torch.stack((z, zero, -x)),
                torch.stack((-y, x, zero)),
            )
        )
        identity = torch.eye(3, device=device, dtype=dtype)
        matrices.append(
            identity + torch.sin(torch.tensor(angle, device=device, dtype=dtype)) * skew
            + (1 - torch.cos(torch.tensor(angle, device=device, dtype=dtype)))
            * (skew @ skew)
        )
    return matrices


def _rotate_evaluation_batch(batch, rotation, shore_mu, shore_std):
    rotation = rotation.to(device=batch["bvec"].device, dtype=batch["bvec"].dtype)
    rotated_bvec = batch["bvec"] @ rotation.transpose(0, 1)
    bval = batch["bval"].squeeze(-1)
    rotated_phi = shore_matrix_torch(bvals=bval, bvecs=rotated_bvec)
    original_signal = torch.bmm(
        batch["shore_phi_matrix"], batch["shore_coeff"].unsqueeze(-1)
    )
    rotated_coeff = torch.linalg.lstsq(rotated_phi, original_signal).solution.squeeze(-1)

    batch["bvec"] = rotated_bvec
    batch["q_direction"] = (
        torch.sqrt(torch.clamp(batch["bval_normalized"], min=0)) * rotated_bvec
    )
    batch["shore_phi_matrix"] = rotated_phi
    batch["shore_coeff"] = rotated_coeff
    batch["shore_coeff_norm"] = (rotated_coeff - shore_mu) / shore_std
    return batch


def evaluate_model_rotation_suite(rotation_count=8, **kwargs):
    """Evaluate the original orientation plus fixed rotations and return flat means."""
    original = evaluate_model_final(**kwargs)
    if rotation_count <= 0:
        return original

    device = kwargs["device"]
    rotated = [
        evaluate_model_final(
            **kwargs,
            deterministic_rotation=rotation,
        )
        for rotation in deterministic_rotation_matrices(rotation_count, device=device)
    ]
    scalar_keys = [
        key
        for key, value in original.items()
        if isinstance(value, (int, float)) and key != "evaluation_seconds"
    ]
    for key in scalar_keys:
        values = [result[key] for result in rotated if key in result]
        if values:
            original[f"rotated_mean_{key}"] = float(np.mean(values))

    original["robust_MSE_signal_patient_macro"] = float(
        np.mean(
            [
                original["MSE_signal_patient_macro"],
                *(result["MSE_signal_patient_macro"] for result in rotated),
            ]
        )
    )
    original["rotation_evaluations"] = rotation_count
    original["evaluation_seconds"] += sum(
        result["evaluation_seconds"] for result in rotated
    )
    return original


def _log_high_mse_voxels(
    batch,
    per_voxel_mse,
    batch_start_idx,
    dataset,
    threshold=10.0,
):
    high_positions = torch.nonzero(
        per_voxel_mse > threshold, as_tuple=True
    )[0].cpu().tolist()
    if not high_positions:
        return

    coords = batch.get("coord")
    subject_names = batch.get("subject_name")
    for batch_position in high_positions:
        global_idx = batch_start_idx + batch_position
        subject_idx, local_idx = dataset._locate_index(global_idx)
        subject_name = (
            subject_names[batch_position]
            if subject_names is not None
            else dataset.subject_data[subject_idx]["subject_name"]
        )
        coord = (
            coords[batch_position].detach().cpu().tolist()
            if coords is not None
            else None
        )
        mse = per_voxel_mse[batch_position].item()
        logging.warning(
            "High signal MSE voxel: mse=%.6f, subject=%s, "
            "local_idx=%d, global_idx=%d, coord=%s",
            mse,
            subject_name,
            local_idx,
            global_idx,
            coord,
        )


def _get_gt_signals(batch, dim=None):
    if dim == 2:
        return batch["norm_sig"][:, 1, 1, :].squeeze(-1)
    if dim == 3:
        return batch["norm_sig"][:, 1, 1, 1, :].squeeze(-1)
    return batch["norm_sig"].squeeze(-1)


def evaluate_model_final_mask(
    dataset, model, device, verbose=True, amp=False, batch_size=64, mode="val",
    use_bval_as_input=True, with_mask=True, dim=None, num_workers=8
):

    candidate_n_gradients_orig = dataset.candidate_n_gradients
    force_shells_orig = dataset.force_shells
    shells = [1000, 2000, 3000]
    # shells = [1000]
    combinations = {}
    if mode == "val":
        candidate_n_gradients = [15]
        combinations[15] = [tuple(shells)]
    else:
        candidate_n_gradients = candidate_n_gradients_orig
        for n in candidate_n_gradients:
            combinations[n] = []
            for i in range(1, len(shells) + 1):
                combinations[n].extend(itertools.combinations(shells, i))

    results = {}
    for n in candidate_n_gradients:
        dataset.candidate_n_gradients = [n]
        for shell_combination in combinations[n]:
            dataset.force_shells = shell_combination
            result = evaluate_model_final(
                dataset=dataset,
                model=model,
                device=device,
                verbose=verbose,
                amp=amp,
                batch_size=batch_size,
                mode=mode,
                use_bval_as_input=use_bval_as_input,
                with_mask=with_mask,
                dim=dim,
                num_workers=num_workers,
            )
            shells_str = "_".join(str(s) for s in shell_combination)
            results[f"{n}_{shells_str}"] = result

    dataset.candidate_n_gradients = candidate_n_gradients_orig
    dataset.force_shells = force_shells_orig
    return results
