import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    dropout: float,
    layernorm: bool,
) -> nn.Sequential:
    layers = []
    previous = in_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(previous, hidden_dim))
        if layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        previous = hidden_dim
    layers.append(nn.Linear(previous, out_dim))
    return nn.Sequential(*layers)


def _masked_meanmax(h: torch.Tensor, mask: torch.Tensor, return_parts=False):
    mask = mask.bool()
    mask_f = mask.unsqueeze(-1).to(h.dtype)
    valid_count = mask.sum(dim=1, keepdim=True).clamp_min(1).to(h.dtype)
    valid_any = mask.any(dim=1)

    h_mean = (h * mask_f).sum(dim=1) / valid_count
    h_max = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
    h_max[~valid_any] = 0
    z = torch.cat([h_mean, h_max], dim=-1)
    return (z, {"mean": h_mean, "max": h_max}) if return_parts else z


def _encode_valid(phi, x, mask, latent_dim):
    output_shape = (*x.shape[:-1], latent_dim)
    if mask.any():
        h_valid = phi(x[mask])
        h = h_valid.new_zeros(output_shape)
        h[mask] = h_valid
        return h
    return x.new_zeros(output_shape)


class StrongLiteSpatialInvariantAttentionSet(nn.Module):
    """Wider lite spatial model without attention across gradients."""

    def __init__(
        self,
        D: int = 5,
        C: int = 50,
        spatial_shape: Sequence[int] = (3, 3, 3),
        latent_dim: int = 160,
        attention_dim: int = 80,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        init_ctx_scale: float = 1e-3,
        use_spatial_context: bool = True,
    ):
        super().__init__()
        self.D = int(D)
        self.C = int(C)
        self.latent_dim = int(latent_dim)
        self.attention_dim = int(attention_dim)
        self.pooled_dim = 2 * self.latent_dim
        self.spatial_shape = tuple(int(size) for size in spatial_shape)
        self.spatial_dims = len(self.spatial_shape)
        self.use_spatial_context = bool(use_spatial_context)

        if self.spatial_dims != 3:
            raise ValueError("spatial_shape must be 3D")
        if any(size <= 0 or size % 2 == 0 for size in self.spatial_shape):
            raise ValueError("all spatial dimensions must be positive and odd")

        self.num_voxels = math.prod(self.spatial_shape)
        self.center_idx = tuple(size // 2 for size in self.spatial_shape)
        self.center_flat_idx = self.num_voxels // 2

        self.phi = _make_mlp(
            self.D,
            (80, self.latent_dim),
            self.latent_dim,
            dropout,
            use_layernorm,
        )
        self.rho = _make_mlp(
            self.pooled_dim,
            (320, 160),
            self.C,
            dropout,
            use_layernorm,
        )

        relative_positions = self._build_relative_positions()
        self.register_buffer(
            "relative_positions", relative_positions, persistent=False
        )
        neighbor_mask = torch.ones(self.num_voxels, dtype=torch.bool)
        neighbor_mask[self.center_flat_idx] = False
        self.register_buffer("neighbor_mask", neighbor_mask, persistent=False)

        if self.use_spatial_context:
            self.spatial_q = nn.Linear(self.latent_dim, self.attention_dim)
            self.spatial_k = nn.Linear(self.latent_dim, self.attention_dim)
            self.spatial_pos = nn.Linear(
                relative_positions.shape[-1], self.attention_dim
            )
            self.spatial_score = nn.Linear(self.attention_dim, 1)
            self.ctx_scale = nn.Parameter(
                torch.full((self.latent_dim,), float(init_ctx_scale))
            )
        else:
            self.register_parameter("ctx_scale", None)

    def _build_relative_positions(self):
        axes = [
            torch.arange(size, dtype=torch.float32)
            for size in self.spatial_shape
        ]
        coordinates = torch.stack(
            torch.meshgrid(*axes, indexing="ij"), dim=-1
        ).reshape(-1, self.spatial_dims)
        center = torch.tensor(self.center_idx, dtype=torch.float32)
        relative = coordinates - center
        normalized = relative / torch.tensor(
            [max(1, size // 2) for size in self.spatial_shape],
            dtype=torch.float32,
        )
        return torch.cat(
            [
                relative,
                normalized,
                relative.abs(),
                relative.square().sum(dim=-1, keepdim=True),
            ],
            dim=-1,
        )

    def _expand_mask(self, mask, x):
        batch_size, n_gradients = x.shape[0], x.shape[-2]
        if tuple(mask.shape) == (batch_size, n_gradients):
            view_shape = (batch_size, *([1] * self.spatial_dims), n_gradients)
            return mask.view(view_shape).expand(
                batch_size, *self.spatial_shape, n_gradients
            )
        if tuple(mask.shape) == tuple(x.shape[:-1]):
            return mask
        raise ValueError(
            f"mask must be {(batch_size, n_gradients)} or "
            f"{tuple(x.shape[:-1])}; got {tuple(mask.shape)}"
        )

    def _extract_center(self, tensor):
        center = (slice(None), *self.center_idx, Ellipsis)
        return tensor[center]

    def _flatten_spatial(self, tensor):
        batch_size = tensor.shape[0]
        if tensor.ndim == self.spatial_dims + 3:
            n_gradients = tensor.shape[-2]
            order = (
                0,
                self.spatial_dims + 1,
                *range(1, self.spatial_dims + 1),
                self.spatial_dims + 2,
            )
            return tensor.permute(order).reshape(
                batch_size, n_gradients, self.num_voxels, self.latent_dim
            )

        n_gradients = tensor.shape[-1]
        order = (
            0,
            self.spatial_dims + 1,
            *range(1, self.spatial_dims + 1),
        )
        return tensor.permute(order).reshape(
            batch_size, n_gradients, self.num_voxels
        )

    @staticmethod
    def _masked_softmax(scores, mask):
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32)
        weights = weights * mask.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(weights.dtype).eps
        )
        return weights.to(scores.dtype)

    def _spatial_context(self, h_all, full_mask, center_h):
        neighbors = self._flatten_spatial(h_all)
        neighbor_valid = self._flatten_spatial(full_mask).bool()
        neighbor_valid = neighbor_valid & self.neighbor_mask.view(1, 1, -1)

        query = self.spatial_q(center_h).unsqueeze(2)
        key = self.spatial_k(neighbors)
        position = self.spatial_pos(
            self.relative_positions.to(neighbors.dtype)
        ).view(1, 1, self.num_voxels, self.attention_dim)
        scores = self.spatial_score(
            torch.tanh(query + key + position)
        ).squeeze(-1)
        weights = self._masked_softmax(scores, neighbor_valid)
        context = (weights.unsqueeze(-1) * neighbors).sum(dim=2)
        return context, weights

    def forward(self, x, mask=None, return_features=False):
        expected_ndim = self.spatial_dims + 3
        if x.ndim != expected_ndim:
            raise ValueError(
                f"x must have {expected_ndim} dimensions; got {tuple(x.shape)}"
            )
        if tuple(x.shape[1:-2]) != self.spatial_shape:
            raise ValueError(
                f"expected spatial shape {self.spatial_shape}; "
                f"got {tuple(x.shape[1:-2])}"
            )
        if x.shape[-1] != self.D:
            raise ValueError(f"expected last dimension {self.D}")

        batch_size, n_gradients = x.shape[0], x.shape[-2]
        if mask is None:
            mask = torch.ones(
                batch_size, n_gradients, dtype=torch.bool, device=x.device
            )
        else:
            mask = mask.bool().to(x.device)

        full_mask = self._expand_mask(mask, x).bool()
        center_mask = self._extract_center(full_mask)

        if self.use_spatial_context:
            h_all = _encode_valid(self.phi, x, full_mask, self.latent_dim)
            center_h = self._extract_center(h_all)
            center_context, spatial_attention = self._spatial_context(
                h_all, full_mask, center_h
            )
            fused_h = (
                center_h
                + self.ctx_scale.view(1, 1, -1) * center_context
            )
        else:
            h_all = None
            center_x = self._extract_center(x)
            center_h = _encode_valid(
                self.phi, center_x, center_mask, self.latent_dim
            )
            center_context = torch.zeros_like(center_h)
            spatial_attention = None
            fused_h = center_h

        fused_h = fused_h * center_mask.unsqueeze(-1).to(fused_h.dtype)
        if return_features:
            z, z_parts = _masked_meanmax(
                fused_h, center_mask, return_parts=True
            )
        else:
            z = _masked_meanmax(fused_h, center_mask)
            z_parts = None
        y = self.rho(z)

        if return_features:
            return {
                "y": y,
                "z": z,
                "z_parts": z_parts,
                "h_all": h_all,
                "center_h": center_h,
                "center_context": center_context,
                "fused_h": fused_h,
                "center_mask": center_mask,
                "full_mask": full_mask,
                "spatial_attention": spatial_attention,
                "ctx_scale": self.ctx_scale,
            }
        return y


class StrongLiteSpatialInvariantAttentionSet3D(
    StrongLiteSpatialInvariantAttentionSet
):
    def __init__(self, **kwargs):
        kwargs.setdefault("spatial_shape", (3, 3, 3))
        if len(kwargs["spatial_shape"]) != 3:
            raise ValueError("The spatial masked-set model requires a 3D spatial_shape")
        super().__init__(**kwargs)
