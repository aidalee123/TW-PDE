from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from types import SimpleNamespace
from typing import Iterable

import numpy as np
from scipy.ndimage import gaussian_filter

from .config import PDEConfig
from .spectral import periodic_wavenumbers


CANONICAL_ORDER = [
    "1",
    "u",
    "u^2",
    "u^3",
    "v",
    "v^2",
    "v^3",
    "uv",
    "u^2 v",
    "u v^2",
    "ux",
    "u ux",
    "u^2 ux",
    "uxx",
    "u uxx",
    "u^2 uxx",
    "uy",
    "u uy",
    "u^2 uy",
    "uxy",
    "uyy",
    "uxxx",
    "u uxxx",
    "u^2 uxxx",
    "uxxxx",
    "vx",
    "vy",
    "vxx",
    "vxy",
    "vyy",
    "lap u",
    "lap v",
    "omega",
    "omega^2",
    "omega_x",
    "omega_y",
    "u omega_x",
    "v omega_y",
    "omega_xx",
    "omega_xy",
    "omega_yy",
    "lap omega",
]

BASE_TERM_ORDER = [
    "u",
    "v",
    "omega",
    "ux",
    "uy",
    "vx",
    "vy",
    "omega_x",
    "omega_y",
    "uxx",
    "uxy",
    "uyy",
    "vxx",
    "vxy",
    "vyy",
    "omega_xx",
    "omega_xy",
    "omega_yy",
    "uxxx",
    "uxxy",
    "uxyy",
    "uyyy",
    "vxxx",
    "vxxy",
    "vxyy",
    "vyyy",
    "omega_xxx",
    "omega_xxy",
    "omega_xyy",
    "omega_yyy",
    "uxxxx",
    "lap u",
    "lap v",
    "lap omega",
]


def _factor_sort_key(name: str) -> tuple[int, str]:
    try:
        return BASE_TERM_ORDER.index(name), name
    except ValueError:
        return 999, name


def _product_name(factors: tuple[str, ...]) -> str:
    counts: dict[str, int] = {}
    for factor in sorted(factors, key=_factor_sort_key):
        counts[factor] = counts.get(factor, 0) + 1
    pieces = []
    for factor in sorted(counts, key=_factor_sort_key):
        count = counts[factor]
        pieces.append(factor if count == 1 else f"{factor}^{count}")
    return " ".join(pieces)


def _complete_product_library(base: dict[str, np.ndarray], max_degree: int = 3, include_constant: bool = True) -> dict[str, np.ndarray]:
    specs = _complete_product_specs(base, max_degree=max_degree, include_constant=include_constant)
    out: dict[str, np.ndarray] = {}
    for name, combo in specs:
        if not combo:
            first = next(iter(base.values()))
            out[name] = np.ones_like(first)
            continue
        arr = np.ones_like(base[combo[0]])
        for factor in combo:
            arr = arr * base[factor]
        out[name] = arr
    return out


def _complete_product_specs(base: Iterable[str] | dict[str, np.ndarray], max_degree: int = 3, include_constant: bool = True) -> list[tuple[str, tuple[str, ...]]]:
    names = sorted(list(base.keys()) if isinstance(base, dict) else list(base), key=_factor_sort_key)
    out: list[tuple[str, tuple[str, ...]]] = []
    if include_constant:
        out.append(("1", tuple()))
    for degree in range(1, max_degree + 1):
        for combo in combinations_with_replacement(names, degree):
            out.append((_product_name(combo), combo))
    return out


def _pdefind_poly_powers(n_variables: int, order: int) -> list[tuple[int, ...]]:
    import itertools
    import operator

    powers: list[tuple[int, ...]] = []
    for degree in range(1, order + 1):
        size = n_variables + degree - 1
        for indices in itertools.combinations(range(size), n_variables - 1):
            starts = [0] + [index + 1 for index in indices]
            stops = indices + (size,)
            powers.append(tuple(map(operator.sub, stops, starts)))
    return powers


def _pdefind_specs(data_names: list[str], derivative_names: list[str], poly_order: int) -> list[tuple[str, tuple[str, ...]]]:
    """PDE-FIND build_Theta library: field polynomials times selected derivatives."""
    specs: list[tuple[str, tuple[str, ...]]] = [("1", tuple())]
    for derivative in derivative_names[1:]:
        specs.append((derivative, (derivative,)))
    for derivative in derivative_names:
        derivative_factors: tuple[str, ...] = tuple() if derivative == "1" else (derivative,)
        for power in _pdefind_poly_powers(len(data_names), poly_order):
            poly_factors: list[str] = []
            for name, exponent in zip(data_names, power, strict=False):
                poly_factors.extend([name] * int(exponent))
            factors = tuple(poly_factors) + derivative_factors
            specs.append((_product_name(factors), factors))
    dedup: dict[str, tuple[str, ...]] = {}
    for name, combo in specs:
        dedup.setdefault(name, combo)
    return [(name, dedup[name]) for name in dedup]


def _scalar_pdefind_specs(max_derivative_order: int) -> list[tuple[str, tuple[str, ...]]]:
    derivatives = ["ux", "uxx", "uxxx"]
    if max_derivative_order >= 4:
        derivatives.append("uxxxx")
    specs: list[tuple[str, tuple[str, ...]]] = [
        ("1", tuple()),
        ("u", ("u",)),
        ("u^2", ("u", "u")),
        ("u^3", ("u", "u", "u")),
    ]
    for derivative in derivatives:
        specs.extend(
            [
                (derivative, (derivative,)),
                (f"u {derivative}", ("u", derivative)),
                (f"u^2 {derivative}", ("u", "u", derivative)),
            ]
        )
    return specs


def _biological_transport_lagergren_specs() -> list[tuple[str, tuple[str, ...]]]:
    return [
        ("1", tuple()),
        ("u", ("u",)),
        ("u^2", ("u", "u")),
        ("ux", ("ux",)),
        ("u ux", ("u", "ux")),
        ("u^2 ux", ("u", "u", "ux")),
        ("uxx", ("uxx",)),
        ("u uxx", ("u", "uxx")),
        ("u^2 uxx", ("u", "u", "uxx")),
        ("ux^2", ("ux", "ux")),
        ("ux uxx", ("ux", "uxx")),
        ("uxx^2", ("uxx", "uxx")),
    ]


def _library_from_specs(base: dict[str, np.ndarray], specs: list[tuple[str, tuple[str, ...]]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, combo in specs:
        if not combo:
            first = next(iter(base.values()))
            out[name] = np.ones_like(first)
            continue
        arr = np.ones_like(base[combo[0]])
        for factor in combo:
            arr = arr * base[factor]
        out[name] = arr
    return out


def _lambda_omega_pdefind_specs() -> list[tuple[str, tuple[str, ...]]]:
    # Compact PDE-FIND-style system library: cubic reaction polynomials plus
    # component Laplacians.  The tensor product of every derivative with every
    # polynomial is intentionally avoided for 2D systems.
    return [
        ("u", ("u",)),
        ("v", ("v",)),
        ("u^3", ("u", "u", "u")),
        ("u^2 v", ("u", "u", "v")),
        ("u v^2", ("u", "v", "v")),
        ("v^3", ("v", "v", "v")),
        ("lap u", ("lap u",)),
        ("lap v", ("lap v",)),
    ]


def _nls_pdefind_specs() -> list[tuple[str, tuple[str, ...]]]:
    return _pdefind_specs(
        ["u", "v"],
        ["1", "ux", "vx", "uxx", "vxx"],
        poly_order=3,
    )


def _gray_scott_pdefind_specs() -> list[tuple[str, tuple[str, ...]]]:
    # PDE-FIND reaction-diffusion library: polynomial terms in the state
    # variables up to degree three, multiplied by first- and second-order
    # derivatives of both components.
    return _pdefind_specs(
        ["u", "v"],
        ["1", "ux", "uy", "uxx", "uxy", "uyy", "vx", "vy", "vxx", "vxy", "vyy"],
        poly_order=3,
    )


def _gray_scott_equation_specs() -> tuple[list[tuple[str, tuple[str, ...]]], list[tuple[str, tuple[str, ...]]]]:
    # PDE-FIND-style system library: each component equation may use the same
    # low-order polynomial reaction terms and both component diffusion terms.
    specs = _gray_scott_pdefind_specs()
    return specs, specs


def _navier_stokes_pdefind_specs() -> list[tuple[str, tuple[str, ...]]]:
    # PDE-FIND Navier--Stokes vorticity library: polynomial terms in
    # omega, u and v up to degree two, multiplied by vorticity derivatives
    # up to second order.
    return _pdefind_specs(
        ["omega", "u", "v"],
        ["1", "omega_x", "omega_y", "omega_xx", "omega_xy", "omega_yy"],
        poly_order=2,
    )


def _block_product(base: dict[str, np.ndarray], combo: tuple[str, ...], block) -> np.ndarray:
    if not combo:
        first = next(iter(base.values()))
        return np.ones_like(first[block])
    arr = np.ones_like(base[combo[0]][block])
    for factor in combo:
        arr = arr * base[factor][block]
    return arr


def _flat_product(base: dict[str, np.ndarray], combo: tuple[str, ...], valid: np.ndarray) -> np.ndarray:
    if not combo:
        first = next(iter(base.values()))
        return np.ones(valid.size, dtype=float)
    arr = np.ones(valid.size, dtype=float)
    for factor in combo:
        arr = arr * base[factor].ravel()[valid]
    return arr


def canonical_term(term: str) -> str:
    term = term.strip()
    replacements = {
        "uu_x": "u ux",
        "u*u_x": "u ux",
        "u ux": "u ux",
        "(u^2)_x": "u ux",
        "0.5 (u^2)_x": "u ux",
        "u_x": "ux",
        "u_xx": "uxx",
        "u_xxx": "uxxx",
        "u_xxxx": "uxxxx",
        "u*u_xx": "u uxx",
        "u^2*u_xx": "u^2 uxx",
        "lap_u": "lap u",
        "lap_v": "lap v",
        "omega_x": "omega_x",
        "omega_y": "omega_y",
        "omega_xx": "omega_xx",
        "omega_yy": "omega_yy",
        "lap_omega": "lap omega",
        "u*omega_x": "u omega_x",
        "v*omega_y": "v omega_y",
    }
    return replacements.get(term, term)


def canonical_support(terms: Iterable[str]) -> tuple[str, ...]:
    canon = {canonical_term(t) for t in terms if canonical_term(t)}
    return tuple(sorted(canon, key=lambda t: (CANONICAL_ORDER.index(t) if t in CANONICAL_ORDER else 999, t)))


def support_key(terms: Iterable[str]) -> str:
    return "|".join(canonical_support(terms))


@dataclass
class DesignMatrix:
    theta: np.ndarray
    target: np.ndarray
    terms: list[str]
    sample_shape: tuple[int, ...]


def load_field(npz_path) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def get_observed_array(payload: dict, config: PDEConfig, noisy: bool = True) -> np.ndarray:
    if config.name in {"lambda_omega", "nonlinear_schrodinger", "gray_scott"}:
        key = "uv_noisy" if noisy and "uv_noisy" in payload else "uv"
    elif config.name == "navier_stokes_vorticity":
        key = "omega_noisy" if noisy and "omega_noisy" in payload else "omega"
    else:
        key = "u_noisy" if noisy and "u_noisy" in payload else "u"
    return np.asarray(payload[key], dtype=np.float64)


def smooth_scalar(u: np.ndarray, config: PDEConfig, strength: float = 1.0) -> np.ndarray:
    if strength <= 0:
        return u.copy()
    # Smoothing is used only for derivative estimation in the candidate generators.
    if config.name == "kdv":
        sigma = (0.5 * strength, 0.75 * strength)
    elif config.name == "kuramoto_sivashinsky":
        sigma = (0.6 * strength, 0.75 * strength)
    else:
        sigma = (0.8 * strength, 1.0 * strength)
    return gaussian_filter(u, sigma=sigma, mode="wrap" if config.boundary == "periodic" else "nearest")


def time_derivative(u: np.ndarray, dt: float) -> np.ndarray:
    return np.gradient(u, dt, axis=0, edge_order=2)


def spectral_derivatives_1d(u: np.ndarray, x: np.ndarray, max_order: int) -> dict[int, np.ndarray]:
    length = float(x[-1] - x[0] + (x[1] - x[0]))
    k = periodic_wavenumbers(u.shape[1], length)
    uhat = np.fft.fft(u, axis=1)
    out = {}
    for order in range(1, max_order + 1):
        out[order] = np.fft.ifft((1j * k)[None, :] ** order * uhat, axis=1).real
    return out


def finite_derivatives_1d(u: np.ndarray, x: np.ndarray, max_order: int) -> dict[int, np.ndarray]:
    dx = float(x[1] - x[0])
    out = {}
    cur = u
    for order in range(1, max_order + 1):
        cur = np.gradient(cur, dx, axis=1, edge_order=2)
        out[order] = cur
    return out


def spectral_derivatives_2d(field: np.ndarray, x: np.ndarray, y: np.ndarray, prefix: str, max_order: int = 3) -> dict[str, np.ndarray]:
    length_x = float(x[-1] - x[0] + (x[1] - x[0]))
    length_y = float(y[-1] - y[0] + (y[1] - y[0]))
    kx = periodic_wavenumbers(field.shape[1], length_x)
    ky = periodic_wavenumbers(field.shape[2], length_y)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    fhat = np.fft.fftn(field, axes=(1, 2))
    out: dict[str, np.ndarray] = {}
    for total in range(1, max_order + 1):
        for ox in range(total, -1, -1):
            oy = total - ox
            suffix = "x" * ox + "y" * oy
            label = f"{prefix}{suffix}"
            multiplier = (1j * kxx) ** ox * (1j * kyy) ** oy
            out[label] = np.fft.ifftn(multiplier[None, :, :] * fhat, axes=(1, 2)).real
    return out


def scalar_feature_arrays(u: np.ndarray, x: np.ndarray, t: np.ndarray, config: PDEConfig, smooth: float = 1.0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    us = smooth_scalar(u, config, smooth)
    max_order = 4 if config.name in {"kuramoto_sivashinsky", "swift_hohenberg"} else 3
    derivs = (
        spectral_derivatives_1d(us, x, max_order)
        if config.boundary == "periodic"
        else finite_derivatives_1d(us, x, max_order)
    )
    ut = time_derivative(us, float(t[1] - t[0]))
    base = {
        "u": us,
        "ux": derivs[1],
        "uxx": derivs[2],
        "uxxx": derivs[3],
    }
    if max_order >= 4:
        base["uxxxx"] = derivs[4]
    if config.name == "biological_transport":
        feats = _library_from_specs(base, _biological_transport_lagergren_specs())
    else:
        feats = _library_from_specs(base, _scalar_pdefind_specs(max_order))
    return feats, ut


def _declared_scalar_terms(config: PDEConfig, terms: list[str]) -> list[str]:
    if config.name == "biological_transport":
        declared = [name for name, _ in _biological_transport_lagergren_specs()]
        return [term for term in declared if term in terms]
    return terms


def _filter_design_terms(design: DesignMatrix, wanted: list[str]) -> DesignMatrix:
    term_to_col = {term: idx for idx, term in enumerate(design.terms)}
    cols = [term_to_col[term] for term in wanted if term in term_to_col]
    if len(cols) == len(design.terms) and wanted == design.terms:
        return design
    return DesignMatrix(
        theta=design.theta[:, cols],
        target=design.target,
        terms=[design.terms[idx] for idx in cols],
        sample_shape=design.sample_shape,
    )


def _interior_mask(config: PDEConfig, shape: tuple[int, int]) -> np.ndarray:
    nt, nx = shape
    mask = np.ones((nt, nx), dtype=bool)
    mask[0, :] = False
    mask[-1, :] = False
    if config.boundary != "periodic":
        mask[:, :2] = False
        mask[:, -2:] = False
    return mask


def build_scalar_strong_matrix(payload: dict, config: PDEConfig, noisy: bool = True, smooth: float = 1.0, max_rows: int = 250_000) -> DesignMatrix:
    u = get_observed_array(payload, config, noisy=noisy)
    if u.ndim == 3:
        pieces = []
        targets = []
        terms: list[str] | None = None
        per_traj_rows = max(1000, max_rows // max(u.shape[0], 1) + 1)
        for idx in range(u.shape[0]):
            sub = dict(payload)
            if "u" in payload:
                sub["u"] = np.asarray(payload["u"])[idx]
            if "u_noisy" in payload:
                sub["u_noisy"] = np.asarray(payload["u_noisy"])[idx]
            design = build_scalar_strong_matrix(sub, config, noisy=noisy, smooth=smooth, max_rows=per_traj_rows)
            pieces.append(design.theta)
            targets.append(design.target)
            terms = design.terms
        theta = np.vstack(pieces)
        target = np.concatenate(targets)
        theta, target = _deterministic_row_subsample(theta, target, max_rows=max_rows)
        return DesignMatrix(theta=theta, target=target, terms=terms or [], sample_shape=(target.shape[0],))
    x = np.asarray(payload["x"], dtype=float)
    t = np.asarray(payload["t"], dtype=float)
    feats, ut = scalar_feature_arrays(u, x, t, config, smooth=smooth)
    terms = _declared_scalar_terms(config, list(feats))
    mask = _interior_mask(config, ut.shape).ravel()
    theta = np.column_stack([feats[name].ravel()[mask] for name in terms])
    target = ut.ravel()[mask]
    theta, target = _deterministic_row_subsample(theta, target, max_rows=max_rows)
    return DesignMatrix(theta=theta, target=target, terms=terms, sample_shape=ut.shape)


def _poly_weights(length: int, power: int = 4) -> np.ndarray:
    if length <= 1:
        return np.ones(length)
    r = np.linspace(-1.0, 1.0, length)
    w = np.maximum(0.0, 1.0 - r**2) ** power
    return w / np.sum(w)


def _poly_test_derivatives(length: int, half_width: float, power: int = 6, max_order: int = 4) -> list[np.ndarray]:
    """Compact polynomial test function and physical-coordinate derivatives."""
    if length <= 1:
        base = np.ones(length, dtype=float)
        return [base] + [np.zeros_like(base) for _ in range(max_order)]
    r = np.linspace(-1.0, 1.0, length)
    poly = np.poly1d([-1.0, 0.0, 1.0]) ** power
    scale = max(float(half_width), 1e-12)
    out = []
    for order in range(max_order + 1):
        deriv = np.polyder(poly, m=order)(r) / (scale**order)
        deriv[np.abs(r) >= 1.0] = 0.0
        out.append(np.asarray(deriv, dtype=float))
    norm = np.max(np.abs(out[0]))
    if norm > 0:
        out = [arr / norm for arr in out]
    return out


def _weak_test_power(config: PDEConfig) -> int:
    return max(1, int(config.params.get("weak_test_power", 6)))


def build_scalar_weak_matrix(payload: dict, config: PDEConfig, noisy: bool = True, smooth: float = 1.0, max_rows: int = 150_000) -> DesignMatrix:
    u = get_observed_array(payload, config, noisy=noisy)
    if u.ndim == 3:
        pieces = []
        targets = []
        terms: list[str] | None = None
        per_traj_rows = max(1000, max_rows // max(u.shape[0], 1) + 1)
        for idx in range(u.shape[0]):
            sub = dict(payload)
            if "u" in payload:
                sub["u"] = np.asarray(payload["u"])[idx]
            if "u_noisy" in payload:
                sub["u_noisy"] = np.asarray(payload["u_noisy"])[idx]
            design = build_scalar_weak_matrix(sub, config, noisy=noisy, smooth=smooth, max_rows=per_traj_rows)
            pieces.append(design.theta)
            targets.append(design.target)
            terms = design.terms
        theta = np.vstack(pieces)
        target = np.concatenate(targets)
        theta, target = _deterministic_row_subsample(theta, target, max_rows=max_rows)
        return DesignMatrix(theta=theta, target=target, terms=terms or [], sample_shape=(target.shape[0],))
    x = np.asarray(payload["x"], dtype=float)
    t = np.asarray(payload["t"], dtype=float)
    noise_sigma = float(payload.get("noise_sigma", 0.0) or 0.0)
    denoised = bool(np.asarray(payload.get("denoised", False)).reshape(-1)[0])
    effective_smooth = 0.0 if denoised else smooth * min(2.5, 1.0 + 2.0 * noise_sigma)
    us = smooth_scalar(u, config, effective_smooth)
    feats, ut = scalar_feature_arrays(u, x, t, config, smooth=effective_smooth)
    terms = _declared_scalar_terms(config, list(feats))
    kx, kt = config.weak_support
    sx, st = config.weak_stride
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    test_power = _weak_test_power(config)
    wx_derivs = _poly_test_derivatives(2 * kx + 1, half_width=kx * dx, power=test_power, max_order=4)
    wt_derivs = _poly_test_derivatives(2 * kt + 1, half_width=kt * dt, power=test_power, max_order=1)
    w = wt_derivs[0][:, None] * wx_derivs[0][None, :]
    wt_x = wt_derivs[0][:, None]
    area = dx * dt

    def weak_term(name: str, block: np.ndarray) -> float:
        if name == "ux":
            return float(-np.sum(block * (wt_x * wx_derivs[1][None, :])) * area)
        if name == "u ux":
            return float(-0.5 * np.sum((block**2) * (wt_x * wx_derivs[1][None, :])) * area)
        if name == "u^2 ux":
            return float(-(1.0 / 3.0) * np.sum((block**3) * (wt_x * wx_derivs[1][None, :])) * area)
        if name == "uxx":
            return float(np.sum(block * (wt_x * wx_derivs[2][None, :])) * area)
        if name == "uxxx":
            return float(-np.sum(block * (wt_x * wx_derivs[3][None, :])) * area)
        if name == "uxxxx":
            return float(np.sum(block * (wt_x * wx_derivs[4][None, :])) * area)
        if name in {"1", "u", "u^2", "u^3"}:
            return float(np.sum((block if name == "u" else np.ones_like(block) if name == "1" else block**int(name[-1])) * w) * area)
        return float(np.sum(feats[name][current_t_slice][:, current_x_idx] * w) * area)

    rows = []
    b = []
    nt, nx = u.shape
    t_centers = range(kt, nt - kt, st)
    if config.boundary == "periodic":
        x_centers = range(0, nx, sx)
    else:
        x_centers = range(kx + 2, nx - kx - 2, sx)
    for ti in t_centers:
        t_slice = slice(ti - kt, ti + kt + 1)
        for xi in x_centers:
            if config.boundary == "periodic":
                x_idx = (np.arange(xi - kx, xi + kx + 1) % nx).astype(int)
                current_t_slice = t_slice
                current_x_idx = x_idx
                block = us[t_slice][:, x_idx]
                rows.append([weak_term(name, block) for name in terms])
                b.append(float(-np.sum(block * (wt_derivs[1][:, None] * wx_derivs[0][None, :])) * area))
            else:
                x_slice = slice(xi - kx, xi + kx + 1)
                current_t_slice = t_slice
                current_x_idx = x_slice
                block = us[t_slice, x_slice]
                rows.append([weak_term(name, block) for name in terms])
                b.append(float(-np.sum(block * (wt_derivs[1][:, None] * wx_derivs[0][None, :])) * area))
    theta = np.asarray(rows)
    target = np.asarray(b)
    theta, target = _deterministic_row_subsample(theta, target, max_rows=max_rows)
    return DesignMatrix(theta=theta, target=target, terms=terms, sample_shape=(len(target),))


def _deterministic_row_subsample(theta: np.ndarray, target: np.ndarray, max_rows: int) -> tuple[np.ndarray, np.ndarray]:
    if theta.shape[0] <= max_rows:
        return theta, target
    idx = np.linspace(0, theta.shape[0] - 1, max_rows).astype(int)
    return theta[idx], target[idx]


def build_lambda_omega_matrix(payload: dict, config: PDEConfig, noisy: bool = True, weak: bool = False, max_rows: int = 150_000) -> DesignMatrix:
    uv = get_observed_array(payload, config, noisy=noisy)
    if uv.ndim == 5:
        pieces = []
        targets = []
        terms: list[str] | None = None
        per_traj_rows = max(2000, max_rows // max(uv.shape[0], 1) + 1)
        for idx in range(uv.shape[0]):
            sub = dict(payload)
            if "uv" in payload:
                sub["uv"] = np.asarray(payload["uv"])[idx]
            if "uv_noisy" in payload:
                sub["uv_noisy"] = np.asarray(payload["uv_noisy"])[idx]
            design = build_lambda_omega_matrix(sub, config, noisy=noisy, weak=weak, max_rows=per_traj_rows)
            pieces.append(design.theta)
            targets.append(design.target)
            terms = design.terms
        theta = np.vstack(pieces)
        target = np.concatenate(targets)
        theta, target = _deterministic_row_subsample(theta, target, max_rows=max_rows)
        return DesignMatrix(theta=theta, target=target, terms=terms or [], sample_shape=(target.shape[0],))
    uv = gaussian_filter(uv, sigma=(0.5, 0, 0.7, 0.7), mode="wrap")
    t = np.asarray(payload["t"], dtype=float)
    x = np.asarray(payload["x"], dtype=float)
    y = np.asarray(payload["y"], dtype=float)
    u = uv[:, 0]
    v = uv[:, 1]
    ut = time_derivative(u, float(t[1] - t[0]))
    vt = time_derivative(v, float(t[1] - t[0]))
    base_factors = {
        "u": u,
        "v": v,
    }
    base_factors.update(spectral_derivatives_2d(u, x, y, "u", max_order=2))
    base_factors.update(spectral_derivatives_2d(v, x, y, "v", max_order=2))
    base_factors["lap u"] = base_factors["uxx"] + base_factors["uyy"]
    base_factors["lap v"] = base_factors["vxx"] + base_factors["vyy"]
    library_specs = _lambda_omega_pdefind_specs()
    library_terms = [name for name, _ in library_specs]
    u_terms = [f"u_eq:{name}" for name in library_terms]
    v_terms = [f"v_eq:{name}" for name in library_terms]
    if weak:
        theta, target = _lambda_weak_project_lazy(base_factors, ut, vt, library_specs, config, max_rows=max_rows)
    else:
        mask = np.ones(ut.shape, dtype=bool)
        mask[0] = False
        mask[-1] = False
        valid = np.flatnonzero(mask.ravel())
        strong_row_cap = min(max_rows, 4_000)
        if valid.size > strong_row_cap:
            pick = np.linspace(0, valid.size - 1, strong_row_cap).astype(int)
            valid = valid[pick]
        n = valid.size
        m = len(library_specs)
        theta = np.zeros((2 * n, 2 * m), dtype=float)
        for col, (_, combo) in enumerate(library_specs):
            arr = _flat_product(base_factors, combo, valid)
            theta[:n, col] = arr
            theta[n:, m + col] = arr
        target = np.concatenate([ut.ravel()[valid], vt.ravel()[valid]])
    theta, target = _deterministic_row_subsample(theta, target, max_rows=max_rows)
    return DesignMatrix(theta=theta, target=target, terms=u_terms + v_terms, sample_shape=target.shape)


def build_nonlinear_schrodinger_matrix(payload: dict, config: PDEConfig, noisy: bool = True, weak: bool = False, max_rows: int = 150_000) -> DesignMatrix:
    uv = get_observed_array(payload, config, noisy=noisy)
    if uv.ndim == 4:
        pieces = []
        targets = []
        terms: list[str] | None = None
        per_traj_rows = max(2000, max_rows // max(uv.shape[0], 1) + 1)
        for idx in range(uv.shape[0]):
            sub = dict(payload)
            if "uv" in payload:
                sub["uv"] = np.asarray(payload["uv"])[idx]
            if "uv_noisy" in payload:
                sub["uv_noisy"] = np.asarray(payload["uv_noisy"])[idx]
            design = build_nonlinear_schrodinger_matrix(sub, config, noisy=noisy, weak=weak, max_rows=per_traj_rows)
            pieces.append(design.theta)
            targets.append(design.target)
            terms = design.terms
        theta = np.vstack(pieces)
        target = np.concatenate(targets)
        theta, target = _deterministic_row_subsample(theta, target, max_rows=max_rows)
        return DesignMatrix(theta=theta, target=target, terms=terms or [], sample_shape=(target.shape[0],))

    uv = np.asarray(uv, dtype=np.float64)
    denoised = bool(np.asarray(payload.get("denoised", False)).reshape(-1)[0])
    smooth_scale = float(config.params.get("system_smooth_scale", 1.0))
    if (not denoised) and smooth_scale > 0.0 and float(payload.get("noise_sigma", 0.0) or 0.0) > 0:
        uv = gaussian_filter(
            uv,
            sigma=(0.45 * smooth_scale, 0.0, 0.65 * smooth_scale),
            mode=("nearest", "nearest", "wrap"),
        )
    t = np.asarray(payload["t"], dtype=float)
    x = np.asarray(payload["x"], dtype=float)
    u = uv[:, 0]
    v = uv[:, 1]
    ut = time_derivative(u, float(t[1] - t[0]))
    vt = time_derivative(v, float(t[1] - t[0]))
    du = spectral_derivatives_1d(u, x, max_order=2)
    dv = spectral_derivatives_1d(v, x, max_order=2)
    base_factors = {
        "u": u,
        "v": v,
        "ux": du[1],
        "vx": dv[1],
        "uxx": du[2],
        "vxx": dv[2],
    }
    library_specs = _nls_pdefind_specs()
    library_terms = [name for name, _ in library_specs]
    u_terms = [f"u_eq:{name}" for name in library_terms]
    v_terms = [f"v_eq:{name}" for name in library_terms]

    if weak:
        kx, kt = config.weak_support
        sx, st = config.weak_stride
        dx = float(x[1] - x[0])
        dt = float(t[1] - t[0])
        test_power = _weak_test_power(config)
        wx_derivs = _poly_test_derivatives(2 * kx + 1, half_width=kx * dx, power=test_power, max_order=2)
        wt_derivs = _poly_test_derivatives(2 * kt + 1, half_width=kt * dt, power=test_power, max_order=1)
        w = wt_derivs[0][:, None] * wx_derivs[0][None, :]
        wt_x = wt_derivs[0][:, None]
        area = dx * dt
        rows = []
        target = []
        nt, nx = ut.shape
        def weak_value(name: str, block) -> float:
            if name == "ux":
                return float(-np.sum(u[block] * (wt_x * wx_derivs[1][None, :])) * area)
            if name == "vx":
                return float(-np.sum(v[block] * (wt_x * wx_derivs[1][None, :])) * area)
            if name == "uxx":
                return float(np.sum(u[block] * (wt_x * wx_derivs[2][None, :])) * area)
            if name == "vxx":
                return float(np.sum(v[block] * (wt_x * wx_derivs[2][None, :])) * area)
            return float(np.sum(_block_product(base_factors, tuple(f for f in next(combo for term, combo in library_specs if term == name)), block) * w) * area)
        for ti in range(kt, nt - kt, st):
            tidx = np.arange(ti - kt, ti + kt + 1)
            for xi in range(0, nx, sx):
                xidx = (np.arange(xi - kx, xi + kx + 1) % nx).astype(int)
                block = np.ix_(tidx, xidx)
                values = np.asarray([weak_value(name, block) for name, _ in library_specs], dtype=float)
                row_u = np.zeros(2 * len(library_specs), dtype=float)
                row_v = np.zeros_like(row_u)
                row_u[: len(library_specs)] = values
                row_v[len(library_specs):] = values
                rows.append(row_u)
                target.append(float(-np.sum(u[block] * (wt_derivs[1][:, None] * wx_derivs[0][None, :])) * area))
                rows.append(row_v)
                target.append(float(-np.sum(v[block] * (wt_derivs[1][:, None] * wx_derivs[0][None, :])) * area))
        theta = np.asarray(rows)
        target_arr = np.asarray(target)
    else:
        mask = np.ones(ut.shape, dtype=bool)
        mask[0] = False
        mask[-1] = False
        valid = np.flatnonzero(mask.ravel())
        strong_row_cap = min(max_rows, 12_000)
        if valid.size > strong_row_cap:
            pick = np.linspace(0, valid.size - 1, strong_row_cap).astype(int)
            valid = valid[pick]
        n = valid.size
        m = len(library_specs)
        theta = np.zeros((2 * n, 2 * m), dtype=float)
        for col, (_, combo) in enumerate(library_specs):
            arr = _flat_product(base_factors, combo, valid)
            theta[:n, col] = arr
            theta[n:, m + col] = arr
        target_arr = np.concatenate([ut.ravel()[valid], vt.ravel()[valid]])
    theta, target_arr = _deterministic_row_subsample(theta, target_arr, max_rows=max_rows)
    return DesignMatrix(theta=theta, target=target_arr, terms=u_terms + v_terms, sample_shape=target_arr.shape)


def build_gray_scott_matrix(payload: dict, config: PDEConfig, noisy: bool = True, weak: bool = False, max_rows: int = 150_000) -> DesignMatrix:
    uv = get_observed_array(payload, config, noisy=noisy)
    if uv.ndim == 5:
        pieces = []
        targets = []
        terms: list[str] | None = None
        per_traj_rows = max(2000, max_rows // max(uv.shape[0], 1) + 1)
        for idx in range(uv.shape[0]):
            sub = dict(payload)
            if "uv" in payload:
                sub["uv"] = np.asarray(payload["uv"])[idx]
            if "uv_noisy" in payload:
                sub["uv_noisy"] = np.asarray(payload["uv_noisy"])[idx]
            design = build_gray_scott_matrix(sub, config, noisy=noisy, weak=weak, max_rows=per_traj_rows)
            pieces.append(design.theta)
            targets.append(design.target)
            terms = design.terms
        theta = np.vstack(pieces)
        target = np.concatenate(targets)
        theta, target = _deterministic_row_subsample(theta, target, max_rows=max_rows)
        return DesignMatrix(theta=theta, target=target, terms=terms or [], sample_shape=(target.shape[0],))

    uv = np.asarray(uv, dtype=np.float64)
    denoised = bool(np.asarray(payload.get("denoised", False)).reshape(-1)[0])
    smooth_scale = float(config.params.get("system_smooth_scale", 1.0))
    time_smooth = float(config.params.get("system_smooth_time_scale", smooth_scale))
    space_smooth = float(config.params.get("system_smooth_space_scale", smooth_scale))
    if (not denoised) and (time_smooth > 0.0 or space_smooth > 0.0) and float(payload.get("noise_sigma", 0.0) or 0.0) > 0:
        uv = gaussian_filter(
            uv,
            sigma=(0.45 * time_smooth, 0.0, 0.65 * space_smooth, 0.65 * space_smooth),
            mode="wrap",
        )
    t = np.asarray(payload["t"], dtype=float)
    x = np.asarray(payload["x"], dtype=float)
    y = np.asarray(payload["y"], dtype=float)
    u = uv[:, 0]
    v = uv[:, 1]
    ut = time_derivative(u, float(t[1] - t[0]))
    vt = time_derivative(v, float(t[1] - t[0]))
    base_factors = {"u": u, "v": v}
    base_factors.update(spectral_derivatives_2d(u, x, y, "u", max_order=2))
    base_factors.update(spectral_derivatives_2d(v, x, y, "v", max_order=2))
    base_factors["lap u"] = base_factors["uxx"] + base_factors["uyy"]
    base_factors["lap v"] = base_factors["vxx"] + base_factors["vyy"]
    u_specs, v_specs = _gray_scott_equation_specs()
    u_terms = [f"u_eq:{name}" for name, _ in u_specs]
    v_terms = [f"v_eq:{name}" for name, _ in v_specs]
    n_u = len(u_specs)
    n_v = len(v_specs)
    if weak:
        full_window = SimpleNamespace(start=0, stop=len(t))
        return build_gray_scott_window_matrices(payload, config, [full_window], noisy=noisy, max_rows=max_rows)[0]
        kx, ky, kt = config.weak_support
        sx, sy, st = config.weak_stride
        dx = float(x[1] - x[0])
        dy = float(y[1] - y[0])
        dt = float(t[1] - t[0])
        test_power = _weak_test_power(config)
        wx_derivs = _poly_test_derivatives(2 * kx + 1, half_width=kx * dx, power=test_power, max_order=2)
        wy_derivs = _poly_test_derivatives(2 * ky + 1, half_width=ky * dy, power=test_power, max_order=2)
        wt_derivs = _poly_test_derivatives(2 * kt + 1, half_width=kt * dt, power=test_power, max_order=1)
        w = wt_derivs[0][:, None, None] * wx_derivs[0][None, :, None] * wy_derivs[0][None, None, :]
        wt_xy = wt_derivs[0][:, None, None]
        lap_weight = wt_xy * (
            wx_derivs[2][None, :, None] * wy_derivs[0][None, None, :]
            + wx_derivs[0][None, :, None] * wy_derivs[2][None, None, :]
        )
        time_weight = wt_derivs[1][:, None, None] * wx_derivs[0][None, :, None] * wy_derivs[0][None, None, :]
        area = dx * dy * dt
        rows = []
        target = []
        nt, nx, ny = ut.shape
        def gray_weak_value(name: str, combo: tuple[str, ...], block) -> float:
            if name == "lap u":
                return float(np.sum(u[block] * lap_weight) * area)
            if name == "lap v":
                return float(np.sum(v[block] * lap_weight) * area)
            return float(np.sum(_block_product(base_factors, combo, block) * w) * area)
        for ti in range(kt, nt - kt, st):
            tidx = np.arange(ti - kt, ti + kt + 1)
            for xi in range(0, nx, sx):
                xidx = (np.arange(xi - kx, xi + kx + 1) % nx).astype(int)
                for yi in range(0, ny, sy):
                    yidx = (np.arange(yi - ky, yi + ky + 1) % ny).astype(int)
                    block = np.ix_(tidx, xidx, yidx)
                    values_u = np.asarray([gray_weak_value(name, combo, block) for name, combo in u_specs], dtype=float)
                    values_v = np.asarray([gray_weak_value(name, combo, block) for name, combo in v_specs], dtype=float)
                    row_u = np.zeros(n_u + n_v, dtype=float)
                    row_v = np.zeros_like(row_u)
                    row_u[:n_u] = values_u
                    row_v[n_u:] = values_v
                    rows.append(row_u)
                    target.append(float(-np.sum(u[block] * time_weight) * area))
                    rows.append(row_v)
                    target.append(float(-np.sum(v[block] * time_weight) * area))
        theta = np.asarray(rows)
        target_arr = np.asarray(target)
    else:
        mask = np.ones(ut.shape, dtype=bool)
        mask[0] = False
        mask[-1] = False
        valid = np.flatnonzero(mask.ravel())
        if valid.size > max_rows:
            pick = np.linspace(0, valid.size - 1, max_rows).astype(int)
            valid = valid[pick]
        n = valid.size
        theta = np.zeros((2 * n, n_u + n_v), dtype=float)
        for col, (_, combo) in enumerate(u_specs):
            theta[:n, col] = _flat_product(base_factors, combo, valid)
        for col, (_, combo) in enumerate(v_specs):
            theta[n:, n_u + col] = _flat_product(base_factors, combo, valid)
        target_arr = np.concatenate([ut.ravel()[valid], vt.ravel()[valid]])
    theta, target_arr = _deterministic_row_subsample(theta, target_arr, max_rows=max_rows)
    return DesignMatrix(theta=theta, target=target_arr, terms=u_terms + v_terms, sample_shape=target_arr.shape)


def _periodic_2d_operators(config: PDEConfig, x: np.ndarray, y: np.ndarray):
    ax, bx, ay, by = config.domain  # type: ignore[misc]
    kx = periodic_wavenumbers(config.nx, bx - ax)
    ky = periodic_wavenumbers(config.ny or config.nx, by - ay)
    return np.meshgrid(kx, ky, indexing="ij")


def _navier_velocity_and_base(omega: np.ndarray, payload: dict, config: PDEConfig) -> tuple[dict[str, np.ndarray], np.ndarray]:
    omega = gaussian_filter(omega, sigma=(0.5, 0.7, 0.7), mode="wrap")
    t = np.asarray(payload["t"], dtype=float)
    x = np.asarray(payload["x"], dtype=float)
    y = np.asarray(payload["y"], dtype=float)
    om_t = time_derivative(omega, float(t[1] - t[0]))
    kxx, kyy = _periodic_2d_operators(config, x, y)
    k2 = kxx**2 + kyy**2
    omega_hat = np.fft.fftn(omega, axes=(1, 2))
    psi_hat = np.zeros_like(omega_hat)
    nonzero = k2 > 0
    psi_hat[:, nonzero] = omega_hat[:, nonzero] / k2[nonzero]
    vel_u = np.fft.ifftn((1j * kyy)[None, :, :] * psi_hat, axes=(1, 2)).real
    vel_v = np.fft.ifftn((-1j * kxx)[None, :, :] * psi_hat, axes=(1, 2)).real
    base_factors = {
        "u": vel_u,
        "v": vel_v,
        "omega": omega,
    }
    base_factors.update(spectral_derivatives_2d(omega, x, y, "omega_", max_order=2))
    base_factors["lap omega"] = base_factors["omega_xx"] + base_factors["omega_yy"]
    return base_factors, om_t


def build_navier_stokes_vorticity_matrix(payload: dict, config: PDEConfig, noisy: bool = True, weak: bool = False, max_rows: int = 150_000) -> DesignMatrix:
    omega = get_observed_array(payload, config, noisy=noisy)
    base_factors, target_field = _navier_velocity_and_base(omega, payload, config)
    library_specs = _navier_stokes_pdefind_specs()
    terms = [name for name, _ in library_specs]
    if weak:
        kx, ky, kt = config.weak_support
        sx, sy, st = config.weak_stride
        t = np.asarray(payload["t"], dtype=float)
        x = np.asarray(payload["x"], dtype=float)
        y = np.asarray(payload["y"], dtype=float)
        dx = float(x[1] - x[0])
        dy = float(y[1] - y[0])
        dt = float(t[1] - t[0])
        test_power = _weak_test_power(config)
        wx_derivs = _poly_test_derivatives(2 * kx + 1, half_width=kx * dx, power=test_power, max_order=2)
        wy_derivs = _poly_test_derivatives(2 * ky + 1, half_width=ky * dy, power=test_power, max_order=2)
        wt_derivs = _poly_test_derivatives(2 * kt + 1, half_width=kt * dt, power=test_power, max_order=1)
        w = wt_derivs[0][:, None, None] * wx_derivs[0][None, :, None] * wy_derivs[0][None, None, :]
        lap_weight = wt_derivs[0][:, None, None] * (
            wx_derivs[2][None, :, None] * wy_derivs[0][None, None, :]
            + wx_derivs[0][None, :, None] * wy_derivs[2][None, None, :]
        )
        time_weight = wt_derivs[1][:, None, None] * wx_derivs[0][None, :, None] * wy_derivs[0][None, None, :]
        area = dx * dy * dt
        rows = []
        target = []
        nt, nx, ny = target_field.shape
        omega_field = base_factors["omega"]
        def ns_weak_value(name: str, combo: tuple[str, ...], block) -> float:
            if name == "lap omega":
                return float(np.sum(omega_field[block] * lap_weight) * area)
            return float(np.sum(_block_product(base_factors, combo, block) * w) * area)
        for ti in range(kt, nt - kt, st):
            x_time = np.arange(ti - kt, ti + kt + 1)
            for xi in range(0, nx, sx):
                xidx = (np.arange(xi - kx, xi + kx + 1) % nx).astype(int)
                for yi in range(0, ny, sy):
                    yidx = (np.arange(yi - ky, yi + ky + 1) % ny).astype(int)
                    block = np.ix_(x_time, xidx, yidx)
                    rows.append([ns_weak_value(name, combo, block) for name, combo in library_specs])
                    target.append(float(-np.sum(omega_field[block] * time_weight) * area))
        theta = np.asarray(rows)
        target_arr = np.asarray(target)
    else:
        mask = np.ones(target_field.shape, dtype=bool)
        mask[0] = False
        mask[-1] = False
        valid = np.flatnonzero(mask.ravel())
        if valid.size > max_rows:
            pick = np.linspace(0, valid.size - 1, max_rows).astype(int)
            valid = valid[pick]
        theta = np.column_stack([_flat_product(base_factors, combo, valid) for _, combo in library_specs])
        target_arr = target_field.ravel()[valid]
    theta, target_arr = _deterministic_row_subsample(theta, target_arr, max_rows=max_rows)
    return DesignMatrix(theta=theta, target=target_arr, terms=terms, sample_shape=target_arr.shape)


def build_navier_stokes_vorticity_window_matrices(
    payload: dict,
    config: PDEConfig,
    windows,
    noisy: bool = True,
    max_rows: int = 150_000,
) -> list[DesignMatrix]:
    """Build weak N-S window matrices while reusing full-field factors.

    The generic path slices the payload and rebuilds velocity, derivatives and
    candidate products for every window.  For the 60-term PDE-FIND vorticity
    library this dominates runtime, so this routine constructs the full-field
    factors once and only aggregates weak-test rows for each window.
    """
    omega = get_observed_array(payload, config, noisy=noisy)
    base_factors, _ = _navier_velocity_and_base(omega, payload, config)
    library_specs = _navier_stokes_pdefind_specs()
    terms = [name for name, _ in library_specs]
    term_fields = [
        np.ones_like(base_factors["omega"]) if not combo else _block_product(base_factors, combo, np.s_[:, :, :])
        for _, combo in library_specs
    ]

    kx, ky, kt = config.weak_support
    sx, sy, st = config.weak_stride
    t = np.asarray(payload["t"], dtype=float)
    x = np.asarray(payload["x"], dtype=float)
    y = np.asarray(payload["y"], dtype=float)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    dt = float(t[1] - t[0])
    test_power = _weak_test_power(config)
    wx_derivs = _poly_test_derivatives(2 * kx + 1, half_width=kx * dx, power=test_power, max_order=2)
    wy_derivs = _poly_test_derivatives(2 * ky + 1, half_width=ky * dy, power=test_power, max_order=2)
    wt_derivs = _poly_test_derivatives(2 * kt + 1, half_width=kt * dt, power=test_power, max_order=1)
    w = wt_derivs[0][:, None, None] * wx_derivs[0][None, :, None] * wy_derivs[0][None, None, :]
    time_weight = wt_derivs[1][:, None, None] * wx_derivs[0][None, :, None] * wy_derivs[0][None, None, :]
    area = dx * dy * dt

    nt, nx, ny = base_factors["omega"].shape
    omega_field = base_factors["omega"]
    out: list[DesignMatrix] = []
    for window in windows:
        rows = []
        target = []
        start = max(int(window.start), 0)
        stop = min(int(window.stop), nt)
        for ti in range(start + kt, stop - kt, st):
            x_time = np.arange(ti - kt, ti + kt + 1)
            for xi in range(0, nx, sx):
                xidx = (np.arange(xi - kx, xi + kx + 1) % nx).astype(int)
                for yi in range(0, ny, sy):
                    yidx = (np.arange(yi - ky, yi + ky + 1) % ny).astype(int)
                    block = np.ix_(x_time, xidx, yidx)
                    rows.append([float(np.sum(field[block] * w) * area) for field in term_fields])
                    target.append(float(-np.sum(omega_field[block] * time_weight) * area))
        theta = np.asarray(rows, dtype=float)
        target_arr = np.asarray(target, dtype=float)
        if theta.ndim == 1:
            theta = theta.reshape(0, len(terms))
        theta, target_arr = _deterministic_row_subsample(theta, target_arr, max_rows=max_rows)
        out.append(DesignMatrix(theta=theta, target=target_arr, terms=terms, sample_shape=target_arr.shape))
    return out


def build_gray_scott_window_matrices(
    payload: dict,
    config: PDEConfig,
    windows,
    noisy: bool = True,
    max_rows: int = 150_000,
) -> list[DesignMatrix]:
    """Build weak Gray--Scott window matrices while reusing full-field factors."""
    uv = get_observed_array(payload, config, noisy=noisy)
    if uv.ndim == 5:
        raise ValueError("Gray--Scott window matrix caching expects a single spatiotemporal field.")
    uv = np.asarray(uv, dtype=np.float64)
    denoised = bool(np.asarray(payload.get("denoised", False)).reshape(-1)[0])
    smooth_scale = float(config.params.get("system_smooth_scale", 1.0))
    time_smooth = float(config.params.get("system_smooth_time_scale", smooth_scale))
    space_smooth = float(config.params.get("system_smooth_space_scale", smooth_scale))
    if (not denoised) and (time_smooth > 0.0 or space_smooth > 0.0) and float(payload.get("noise_sigma", 0.0) or 0.0) > 0:
        uv = gaussian_filter(
            uv,
            sigma=(0.45 * time_smooth, 0.0, 0.65 * space_smooth, 0.65 * space_smooth),
            mode="wrap",
        )

    t = np.asarray(payload["t"], dtype=float)
    x = np.asarray(payload["x"], dtype=float)
    y = np.asarray(payload["y"], dtype=float)
    u = uv[:, 0]
    v = uv[:, 1]
    base_factors = {"u": u, "v": v}
    base_factors.update(spectral_derivatives_2d(u, x, y, "u", max_order=2))
    base_factors.update(spectral_derivatives_2d(v, x, y, "v", max_order=2))
    base_factors["lap u"] = base_factors["uxx"] + base_factors["uyy"]
    base_factors["lap v"] = base_factors["vxx"] + base_factors["vyy"]

    u_specs, v_specs = _gray_scott_equation_specs()
    if [name for name, _ in u_specs] != [name for name, _ in v_specs]:
        raise ValueError("Gray--Scott cached window builder expects matched component libraries.")
    component_terms = [name for name, _ in u_specs]
    n_terms = len(component_terms)
    terms = [f"u_eq:{name}" for name in component_terms] + [f"v_eq:{name}" for name in component_terms]
    term_fields = [
        np.ones_like(u) if not combo else _block_product(base_factors, combo, np.s_[:, :, :])
        for _, combo in u_specs
    ]

    kx, ky, kt = config.weak_support
    sx, sy, st = config.weak_stride
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    dt = float(t[1] - t[0])
    test_power = _weak_test_power(config)
    wx_derivs = _poly_test_derivatives(2 * kx + 1, half_width=kx * dx, power=test_power, max_order=2)
    wy_derivs = _poly_test_derivatives(2 * ky + 1, half_width=ky * dy, power=test_power, max_order=2)
    wt_derivs = _poly_test_derivatives(2 * kt + 1, half_width=kt * dt, power=test_power, max_order=1)
    w = wt_derivs[0][:, None, None] * wx_derivs[0][None, :, None] * wy_derivs[0][None, None, :]
    time_weight = wt_derivs[1][:, None, None] * wx_derivs[0][None, :, None] * wy_derivs[0][None, None, :]
    area = dx * dy * dt

    nt, nx, ny = u.shape
    out: list[DesignMatrix] = []
    for window in windows:
        rows = []
        target = []
        start = max(int(window.start), 0)
        stop = min(int(window.stop), nt)
        for ti in range(start + kt, stop - kt, st):
            tidx = np.arange(ti - kt, ti + kt + 1)
            for xi in range(0, nx, sx):
                xidx = (np.arange(xi - kx, xi + kx + 1) % nx).astype(int)
                for yi in range(0, ny, sy):
                    yidx = (np.arange(yi - ky, yi + ky + 1) % ny).astype(int)
                    block = np.ix_(tidx, xidx, yidx)
                    values = np.asarray([float(np.sum(field[block] * w) * area) for field in term_fields], dtype=float)
                    row_u = np.zeros(2 * n_terms, dtype=float)
                    row_v = np.zeros_like(row_u)
                    row_u[:n_terms] = values
                    row_v[n_terms:] = values
                    rows.append(row_u)
                    target.append(float(-np.sum(u[block] * time_weight) * area))
                    rows.append(row_v)
                    target.append(float(-np.sum(v[block] * time_weight) * area))
        theta = np.asarray(rows, dtype=float)
        target_arr = np.asarray(target, dtype=float)
        if theta.ndim == 1:
            theta = theta.reshape(0, 2 * n_terms)
        theta, target_arr = _deterministic_row_subsample(theta, target_arr, max_rows=max_rows)
        out.append(DesignMatrix(theta=theta, target=target_arr, terms=terms, sample_shape=target_arr.shape))
    return out


def _lambda_weak_project_lazy(
    base: dict[str, np.ndarray],
    ut: np.ndarray,
    vt: np.ndarray,
    library_specs: list[tuple[str, tuple[str, ...]]],
    config: PDEConfig,
    max_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    kx, ky, kt = config.weak_support
    sx, sy, st = config.weak_stride
    wx = _poly_weights(2 * kx + 1)
    wy = _poly_weights(2 * ky + 1)
    wt = _poly_weights(2 * kt + 1)
    w = wt[:, None, None] * wx[None, :, None] * wy[None, None, :]
    nt, nx, ny = ut.shape
    centers: list[tuple[int, int, int]] = []
    for ti in range(kt, nt - kt, st):
        for xi in range(0, nx, sx):
            for yi in range(0, ny, sy):
                centers.append((ti, xi, yi))
    weak_row_cap = min(max_rows, 12_000)
    max_centers = max(1, weak_row_cap // 2)
    if len(centers) > max_centers:
        pick = np.linspace(0, len(centers) - 1, max_centers).astype(int)
        centers = [centers[int(i)] for i in pick]

    n_terms = len(library_specs)
    theta = np.zeros((2 * len(centers), 2 * n_terms), dtype=float)
    target = np.zeros(2 * len(centers), dtype=float)
    time_offsets = np.arange(-kt, kt + 1)
    for row, (ti, xi, yi) in enumerate(centers):
        tidx = ti + time_offsets
        xidx = (np.arange(xi - kx, xi + kx + 1) % nx).astype(int)
        yidx = (np.arange(yi - ky, yi + ky + 1) % ny).astype(int)
        block = np.ix_(tidx, xidx, yidx)
        values = np.asarray([float(np.sum(_block_product(base, combo, block) * w)) for _, combo in library_specs], dtype=float)
        theta[2 * row, :n_terms] = values
        theta[2 * row + 1, n_terms:] = values
        target[2 * row] = float(np.sum(ut[block] * w))
        target[2 * row + 1] = float(np.sum(vt[block] * w))
    return theta, target


def build_design_matrix(payload: dict, config: PDEConfig, backend: str, noisy: bool = True) -> DesignMatrix:
    if config.name == "lambda_omega":
        return build_lambda_omega_matrix(payload, config, noisy=noisy, weak=backend.lower() in {"weak-sindy", "certification"})
    if config.name == "nonlinear_schrodinger":
        return build_nonlinear_schrodinger_matrix(payload, config, noisy=noisy, weak=backend.lower() in {"weak-sindy", "certification"})
    if config.name == "gray_scott":
        return build_gray_scott_matrix(payload, config, noisy=noisy, weak=backend.lower() in {"weak-sindy", "certification"})
    if config.name == "navier_stokes_vorticity":
        return build_navier_stokes_vorticity_matrix(payload, config, noisy=noisy, weak=backend.lower() in {"weak-sindy", "certification"})
    if config.name in {"allen_cahn", "chafee_infante"}:
        if backend.lower() in {"weak-sindy", "certification"}:
            return build_scalar_weak_matrix(payload, config, noisy=noisy, smooth=0.0)
        return build_scalar_strong_matrix(payload, config, noisy=noisy, smooth=0.0)
    if backend.lower() in {"weak-sindy", "certification"}:
        return build_scalar_weak_matrix(payload, config, noisy=noisy)
    smooth = 1.0 if backend.lower() != "deepymod" else 1.4
    return build_scalar_strong_matrix(payload, config, noisy=noisy, smooth=smooth)


def true_coefficients(config: PDEConfig) -> dict[str, float]:
    if config.name == "viscous_burgers":
        return {"u ux": -1.0, "uxx": 0.1}
    if config.name == "kdv":
        return {"u ux": -1.0, "uxxx": -1.0}
    if config.name == "allen_cahn":
        return {"u": 1.0, "u^3": -1.0, "uxx": 0.003}
    if config.name == "kuramoto_sivashinsky":
        return {"u ux": -1.0, "uxx": -1.0, "uxxxx": -1.0}
    if config.name == "swift_hohenberg":
        r = float(config.params["r"])
        return {"u": r - 1.0, "u^3": -1.0, "uxx": -2.0, "uxxxx": -1.0}
    if config.name == "advection_diffusion":
        return {"ux": -float(config.params["c"]), "uxx": float(config.params["D"])}
    if config.name == "chafee_infante":
        return {"uxx": 1.0, "u": -1.0, "u^3": 1.0}
    if config.name == "fisher_kpp_llm4ed":
        return {"u uxx": 0.02, "ux^2": 0.02, "u": 10.0, "u^2": -10.0}
    if config.name == "biological_transport":
        return {"u uxx": 0.02, "ux^2": 0.02, "u": 10.0, "u^2": -10.0}
    if config.name == "nagumo_reaction_diffusion":
        diffusion = float(config.params["D"])
        rate = float(config.params["k"])
        threshold = float(config.params["a"])
        return {
            "uxx": diffusion,
            "u": -rate * threshold,
            "u^2": rate * (1.0 + threshold),
            "u^3": -rate,
        }
    if config.name == "allen_cahn_neurosym":
        return {"uxx": 0.1, "u": 5.0, "u^3": -5.0}
    if config.name == "lambda_omega":
        return {
            "u_eq:lap u": 0.1,
            "u_eq:u": 1.0,
            "u_eq:u^3": -1.0,
            "u_eq:u v^2": -1.0,
            "u_eq:u^2 v": 1.0,
            "u_eq:v^3": 1.0,
            "v_eq:lap v": 0.1,
            "v_eq:v": 1.0,
            "v_eq:u^2 v": -1.0,
            "v_eq:v^3": -1.0,
            "v_eq:u^3": -1.0,
            "v_eq:u v^2": -1.0,
        }
    if config.name == "nonlinear_schrodinger":
        return {
            "u_eq:vxx": 0.5,
            "u_eq:u^2 v": 1.0,
            "u_eq:v^3": 1.0,
            "v_eq:uxx": -0.5,
            "v_eq:u^3": -1.0,
            "v_eq:u v^2": -1.0,
        }
    if config.name == "gray_scott":
        feed = float(config.params["F"])
        kill = float(config.params["k"])
        return {
            "u_eq:uxx": float(config.params["D_u"]),
            "u_eq:uyy": float(config.params["D_u"]),
            "u_eq:u v^2": -1.0,
            "u_eq:1": feed,
            "u_eq:u": -feed,
            "v_eq:vxx": float(config.params["D_v"]),
            "v_eq:vyy": float(config.params["D_v"]),
            "v_eq:u v^2": 1.0,
            "v_eq:v": -(feed + kill),
        }
    if config.name == "navier_stokes_vorticity":
        return {"u omega_x": -1.0, "v omega_y": -1.0, "omega_xx": 0.01, "omega_yy": 0.01}
    raise ValueError(config.name)
