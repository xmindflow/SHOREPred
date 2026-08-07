from torch import nn
import torch
from torch.nn import functional as F


class ShoreMSELoss(nn.Module):
    def __init__(self, device="cuda"):
        super(ShoreMSELoss, self).__init__()
        self.device = device
        self.shore_weight = torch.tensor(1.0, device=device)

    def forward(self, pred_shore_normalized: torch.Tensor | dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute the MSE loss between predicted and target SHORE coefficients.

        Args:
            pred_shore_normalized (torch.Tensor): Predicted SHORE coefficients of shape (B, C).
            batch (dict): A dictionary containing the target SHORE coefficients with key "shore_coeff_norm".
        Returns:
            torch.Tensor: Computed MSE loss.
        """
        if isinstance(pred_shore_normalized, dict):
            pred_shore_normalized = pred_shore_normalized["y"]

        loss = F.mse_loss(pred_shore_normalized, batch["shore_coeff_norm"])
        return {"ShoreMSELoss": loss}, {"ShoreMSELoss_weight": self.shore_weight}


class ShoreHuberLoss(nn.Module):
    def __init__(self, device="cuda", delta=1.0):
        super(ShoreHuberLoss, self).__init__()
        self.device = device
        self.delta = float(delta)
        self.shore_weight = torch.tensor(1.0, device=device)

    def forward(self, pred_shore_normalized: torch.Tensor | dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(pred_shore_normalized, dict):
            pred_shore_normalized = pred_shore_normalized["y"]

        loss = F.huber_loss(
            pred_shore_normalized,
            batch["shore_coeff_norm"],
            delta=self.delta,
        )
        return {"ShoreHuberLoss": loss}, {"ShoreHuberLoss_weight": self.shore_weight}


class SignalMSELossFinal(nn.Module):
    def __init__(
        self,
        shore_mu=None,
        shore_std=None,
        device="cuda",
        dim: int | None = None,
        query_based=False,
        all_signals_masked=False,
        shore_coeff_loss="mse",
        shore_huber_delta=1.0,
    ):
        super(SignalMSELossFinal, self).__init__()
        self.device = device
        self.signal_weight = torch.tensor(1.0, device=device)
        self.shore_mu = shore_mu.to(device=device)
        self.shore_std = shore_std.to(device=device)
        self.norm_sig_key = "norm_sig"
        self.query_based = query_based
        self.all_signals_masked = all_signals_masked

        if dim not in [2, 3, None]:
            raise ValueError("dim must be either 2, 3, or None")

        if dim == 3:
            self._target_index = (slice(None), 1, 1, 1, slice(1, None))
        elif dim == 2:
            self._target_index = (slice(None), 1, 1, slice(1, None))
        else:
            self._target_index = (slice(None), slice(1, None))

    def _normalize_shore_coeffs(self, shore_coeff):
        return (shore_coeff - self.shore_mu) / self.shore_std

    def _denormalize_shore_coeffs(self, shore_coeff_norm):
        return shore_coeff_norm * self.shore_std + self.shore_mu

    def forward(self, pred_shore_normalized: torch.Tensor | dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute the MSE loss between predicted and target normalized signals.

        Args:
            pred_shore_normalized (torch.Tensor): Predicted normalized SHORE coefficients of shape (B, C).
            batch (dict): A dictionary containing the target normalized signals with key "signals_norm".
        Returns:
            torch.Tensor: Computed MSE loss.
        """
        if isinstance(pred_shore_normalized, dict):
            pred_shore_normalized = pred_shore_normalized["y"]

        pred_shore_denorm = self._denormalize_shore_coeffs(
            pred_shore_normalized)
        shore_matrix = batch["shore_phi_matrix"][:, 1:]
        target = batch[self.norm_sig_key][self._target_index].squeeze(-1)
        pred_signal = torch.bmm(
            shore_matrix, pred_shore_denorm.unsqueeze(2)).squeeze(2)

        if "mask" in batch:
            loss = self._masked_signal_mse(
                pred_signal, target, batch["mask"][:, 1:])
        else:
            loss = F.mse_loss(pred_signal, target)

        return {"SignalMSELoss": loss}, {"SignalMSELoss_weight": self.signal_weight}

    def _masked_signal_mse(self, pred_signal, target, mask):
        if self.query_based:
            valid_mask = ~mask
        else:
            valid_mask = mask

        if self.all_signals_masked:
            valid_mask = torch.ones_like(mask, dtype=torch.bool)

        loss = F.mse_loss(pred_signal, target, reduction="none")
        denom = valid_mask.sum().clamp_min(1.0)
        return (loss * valid_mask).sum() / denom


class CoeffReconstructionSignalLossFinal(nn.Module):
    """Compare signals reconstructed from predicted and target SHORE coefficients."""

    def __init__(
        self,
        shore_mu,
        shore_std,
        device="cuda",
        query_based=False,
        all_signals_masked=False,
        loss_name="mse",
        huber_delta=1.0,
    ):
        super().__init__()
        if loss_name not in {"mse", "huber"}:
            raise ValueError(f"Unknown coefficient-reconstruction signal loss: {loss_name}")

        self.shore_mu = shore_mu.to(device=device)
        self.shore_std = shore_std.to(device=device)
        self.query_based = query_based
        self.all_signals_masked = all_signals_masked
        self.loss_name = loss_name
        self.huber_delta = float(huber_delta)
        self.signal_weight = torch.tensor(1.0, device=device)
        self.loss_key = (
            "CoeffReconstructionSignalMSELoss"
            if loss_name == "mse"
            else "CoeffReconstructionSignalHuberLoss"
        )

    def _denormalize_shore_coeffs(self, shore_coeff_norm):
        return shore_coeff_norm * self.shore_std + self.shore_mu

    def forward(
        self,
        pred_shore_normalized: torch.Tensor | dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ):
        if isinstance(pred_shore_normalized, dict):
            pred_shore_normalized = pred_shore_normalized["y"]

        pred_coeff = self._denormalize_shore_coeffs(pred_shore_normalized)
        target_coeff = self._denormalize_shore_coeffs(batch["shore_coeff_norm"])
        shore_matrix = batch["shore_phi_matrix"][:, 1:]
        pred_signal = torch.bmm(shore_matrix, pred_coeff.unsqueeze(-1)).squeeze(-1)
        target_signal = torch.bmm(
            shore_matrix, target_coeff.unsqueeze(-1)
        ).squeeze(-1)

        reduction = "none" if "mask" in batch else "mean"
        if self.loss_name == "mse":
            element_loss = F.mse_loss(pred_signal, target_signal, reduction=reduction)
        else:
            element_loss = F.huber_loss(
                pred_signal,
                target_signal,
                delta=self.huber_delta,
                reduction=reduction,
            )

        if "mask" in batch:
            element_loss = self._masked_mean(element_loss, batch["mask"][:, 1:])

        return {self.loss_key: element_loss}, {
            f"{self.loss_key}_weight": self.signal_weight
        }

    def _masked_mean(self, element_loss, mask):
        valid_mask = ~mask if self.query_based else mask
        if self.all_signals_masked:
            valid_mask = torch.ones_like(mask, dtype=torch.bool)
        return (element_loss * valid_mask).sum() / valid_mask.sum().clamp_min(1)


class CombinedLossFinal(nn.Module):
    def __init__(
        self,
        shore_loss_weight=0.5,
        signal_loss_weight=0.5,
        shore_mu=None,
        shore_std=None,
        device="cuda",
        dim: int | None = None,
        query_based=False,
        all_signals_masked=False,
        shore_coeff_loss="mse",
        shore_huber_delta=1.0,
    ):
        super(CombinedLossFinal, self).__init__()
        self.shore_loss_weight = torch.tensor(shore_loss_weight, device=device)
        self.signal_loss_weight = torch.tensor(
            signal_loss_weight, device=device)
        self.shore_loss_fn = build_shore_coeff_loss(
            loss_name=shore_coeff_loss,
            device=device,
            huber_delta=shore_huber_delta,
        )
        self.signal_loss_fn = SignalMSELossFinal(
            shore_mu=shore_mu,
            shore_std=shore_std,
            device=device,
            dim=dim,
            query_based=query_based,
            all_signals_masked=all_signals_masked,
        )

    def forward(self, pred_shore_normalized: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute the combined loss as a weighted sum of SHORE MSE loss and Signal MSE loss.

        Args:
            pred_shore_normalized (torch.Tensor): Predicted normalized SHORE coefficients of shape (B, C).
            batch (dict): A dictionary containing the target normalized SHORE coefficients and signals.
        Returns:
            torch.Tensor: Computed combined loss.
        """
        shore_loss, _ = self.shore_loss_fn(pred_shore_normalized, batch)
        signal_loss, _ = self.signal_loss_fn(pred_shore_normalized, batch)
        shore_key = next(iter(shore_loss))
        loss = {
            shore_key: shore_loss[shore_key],
            "SignalMSELoss": signal_loss["SignalMSELoss"],
        }
        weights = {
            f"{shore_key}_weight": self.shore_loss_weight,
            "SignalMSELoss_weight": self.signal_loss_weight,
        }
        return loss, weights


class CombinedCoeffReconstructionLossFinal(nn.Module):
    """Combine coefficient-space loss with coefficient-reconstructed signal loss."""

    def __init__(
        self,
        shore_loss_weight=0.5,
        signal_loss_weight=0.5,
        shore_mu=None,
        shore_std=None,
        device="cuda",
        query_based=False,
        all_signals_masked=False,
        shore_coeff_loss="mse",
        shore_huber_delta=1.0,
        reconstructed_signal_loss="mse",
        signal_huber_delta=1.0,
    ):
        super().__init__()
        self.shore_loss_weight = torch.tensor(shore_loss_weight, device=device)
        self.signal_loss_weight = torch.tensor(signal_loss_weight, device=device)
        self.shore_loss_fn = build_shore_coeff_loss(
            loss_name=shore_coeff_loss,
            device=device,
            huber_delta=shore_huber_delta,
        )
        self.signal_loss_fn = CoeffReconstructionSignalLossFinal(
            shore_mu=shore_mu,
            shore_std=shore_std,
            device=device,
            query_based=query_based,
            all_signals_masked=all_signals_masked,
            loss_name=reconstructed_signal_loss,
            huber_delta=signal_huber_delta,
        )

    def forward(self, pred_shore_normalized, batch):
        shore_loss, _ = self.shore_loss_fn(pred_shore_normalized, batch)
        signal_loss, _ = self.signal_loss_fn(pred_shore_normalized, batch)
        shore_key = next(iter(shore_loss))
        signal_key = next(iter(signal_loss))
        return {
            shore_key: shore_loss[shore_key],
            signal_key: signal_loss[signal_key],
        }, {
            f"{shore_key}_weight": self.shore_loss_weight,
            f"{signal_key}_weight": self.signal_loss_weight,
        }


def build_shore_coeff_loss(loss_name="mse", device="cuda", huber_delta=1.0):
    if loss_name == "mse":
        return ShoreMSELoss(device=device)
    if loss_name == "huber":
        return ShoreHuberLoss(device=device, delta=huber_delta)
    raise ValueError(f"Unknown SHORE coefficient loss: {loss_name}")


SignalMSELossFinalWithMask = SignalMSELossFinal
CombinedLossFinalWithMask = CombinedLossFinal
CombinedCoeffReconstructionLossFinalWithMask = CombinedCoeffReconstructionLossFinal
