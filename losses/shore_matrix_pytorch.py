import math
import torch

BIG_DELTA = 0.0431
SMALL_DELTA = 0.0106
TAU = float(BIG_DELTA - (SMALL_DELTA / 3.0))


def shore_num_coeffs(radial_order: int) -> int:
    if radial_order < 0 or radial_order % 2 != 0:
        raise ValueError("radial_order must be a non-negative even integer")
    f = radial_order // 2
    return (f + 1) * (f + 2) * (4 * f + 3) // 6


def _cart2sphere(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, eps: float = 1e-12):
    r = torch.sqrt(x * x + y * y + z * z)
    theta = torch.acos(torch.clamp(z / torch.clamp(r, min=eps), -1.0, 1.0))
    phi = torch.atan2(y, x)
    theta = torch.where(r > eps, theta, torch.zeros_like(theta))
    phi = torch.where(r > eps, phi, torch.zeros_like(phi))
    return r, theta, phi


def _assoc_legendre(l: int, m: int, x: torch.Tensor) -> torch.Tensor:
    if l < 0 or m < 0 or m > l:
        raise ValueError(f"Need l >= 0 and 0 <= m <= l, got l={l}, m={m}")

    p_mm = torch.ones_like(x)
    if m > 0:
        somx2 = torch.sqrt(torch.clamp(1.0 - x * x, min=0.0))
        fact = 1.0
        for _ in range(1, m + 1):
            p_mm = -p_mm * fact * somx2
            fact += 2.0

    if l == m:
        return p_mm

    p_mmp1 = x * (2 * m + 1) * p_mm
    if l == m + 1:
        return p_mmp1

    p_lm_minus2 = p_mm
    p_lm_minus1 = p_mmp1
    for ll in range(m + 2, l + 1):
        p_lm = (
            ((2 * ll - 1) * x * p_lm_minus1) - ((ll + m - 1) * p_lm_minus2)
        ) / (ll - m)
        p_lm_minus2 = p_lm_minus1
        p_lm_minus1 = p_lm

    return p_lm_minus1


def _real_sh_descoteaux(m: int, l: int, theta: torch.Tensor, phi: torch.Tensor, legacy: bool) -> torch.Tensor:
    abs_m = abs(m)
    x = torch.cos(theta)

    p_lm = _assoc_legendre(l, abs_m, x)

    log_norm = 0.5 * (
        math.log((2 * l + 1) / (4 * math.pi))
        + torch.lgamma(torch.tensor(l - abs_m + 1,
                       dtype=theta.dtype, device=theta.device))
        - torch.lgamma(torch.tensor(l + abs_m + 1,
                       dtype=theta.dtype, device=theta.device))
    )
    norm = torch.exp(log_norm)

    if m == 0:
        return norm * p_lm

    base = math.sqrt(2.0) * norm * p_lm

    if m > 0:
        return base * torch.sin(abs_m * phi)

    sign = 1.0 if legacy else ((-1.0) ** abs_m)
    return sign * base * torch.cos(abs_m * phi)


def _genlaguerre(n: int, alpha: float, x: torch.Tensor) -> torch.Tensor:
    if n < 0:
        raise ValueError(f"Need n >= 0, got n={n}")

    if n == 0:
        return torch.ones_like(x)

    l0 = torch.ones_like(x)
    l1 = (1.0 + alpha) - x
    if n == 1:
        return l1

    for k in range(2, n + 1):
        lk = (((2 * k - 1 + alpha) - x) * l1 - (k - 1 + alpha) * l0) / k
        l0 = l1
        l1 = lk

    return l1


def _kappa(zeta: float, n: int, ell: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    zeta_t = torch.tensor(zeta, dtype=dtype, device=device)
    log_kappa = 0.5 * (
        math.log(2.0)
        + torch.lgamma(torch.tensor(n - ell + 1, dtype=dtype, device=device))
        - 1.5 * torch.log(zeta_t)
        - torch.lgamma(torch.tensor(n + 1.5, dtype=dtype, device=device))
    )
    return torch.exp(log_kappa)


def shore_matrix_torch(
    bvals: torch.Tensor,
    bvecs: torch.Tensor,
    radial_order: int = 6,
    zeta: float = 700.0,
    tau: float = TAU,
    b0_threshold: float = 50.0,
    legacy: bool = True,
) -> torch.Tensor:
    """
    Batched SHORE matrix.

    Parameters
    ----------
    bvals : (..., G)
    bvecs : (..., G, 3)
    radial_order : even int
    zeta : float
    tau : float
    b0_threshold : float
        Entries with bval <= b0_threshold are treated as q=0.
    legacy : bool
        True  -> mimic current DIPY default descoteaux07 legacy behavior
        False -> use non-legacy Descoteaux basis

    Returns
    -------
    M : (..., G, C)
        C = number of SHORE coefficients for radial_order
    """
    if radial_order < 0 or radial_order % 2 != 0:
        raise ValueError("radial_order must be a non-negative even integer")

    if bvals.ndim < 1:
        raise ValueError("bvals must have shape (..., G)")
    if bvecs.ndim < 2 or bvecs.shape[-1] != 3:
        raise ValueError("bvecs must have shape (..., G, 3)")
    if bvals.shape != bvecs.shape[:-1]:
        raise ValueError(
            f"Expected bvals.shape == bvecs.shape[:-1], got {bvals.shape} vs {bvecs.shape[:-1]}")

    dtype = bvals.dtype
    device = bvals.device

    if not torch.is_floating_point(bvals):
        raise TypeError("bvals must be floating point")
    if not torch.is_floating_point(bvecs):
        raise TypeError("bvecs must be floating point")
    if bvecs.device != device:
        raise ValueError("bvals and bvecs must be on the same device")
    if bvecs.dtype != dtype:
        bvecs = bvecs.to(dtype=dtype)

    qvals = torch.sqrt(torch.clamp(bvals, min=0.0) / (4.0 * math.pi**2 * tau))
    qvals = torch.where(bvals <= b0_threshold, torch.zeros_like(qvals), qvals)

    qgrad = qvals.unsqueeze(-1) * bvecs
    r, theta, phi = _cart2sphere(qgrad[..., 0], qgrad[..., 1], qgrad[..., 2])

    x = (r * r) / zeta
    exp_term = torch.exp(-(r * r) / (2.0 * zeta))

    cols = []
    for ell in range(0, radial_order + 1, 2):
        radial_max = (radial_order + ell) // 2
        angular_pow = x.pow(ell / 2.0) if ell > 0 else torch.ones_like(x)

        for n in range(ell, radial_max + 1):
            lag = _genlaguerre(n - ell, ell + 0.5, x)
            kap = _kappa(zeta, n, ell, dtype=dtype, device=device)

            radial_part = lag * exp_term * kap * angular_pow

            for m in range(-ell, ell + 1):
                ylm = _real_sh_descoteaux(m, ell, theta, phi, legacy=legacy)
                cols.append(radial_part * ylm)

    return torch.stack(cols, dim=-1)
