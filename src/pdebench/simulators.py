from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import scipy.io as sio
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import factorized

from .config import CONFIGS, PDEConfig, config_to_jsonable, get_config
from .spectral import etdrk4_coefficients, etdrk4_step, periodic_wavenumbers


def _saved_times(config: PDEConfig) -> np.ndarray:
    return np.linspace(0.0, config.t_final, config.n_saved)


def _save_npz(path: Path, config: PDEConfig, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = config_to_jsonable(config)
    payload = dict(payload)
    payload["metadata_json"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **payload)


def _scalar_periodic_x(config: PDEConfig) -> tuple[np.ndarray, float, np.ndarray]:
    a, b = config.domain  # type: ignore[misc]
    x = np.linspace(a, b, config.nx, endpoint=False)
    length = b - a
    k = periodic_wavenumbers(config.nx, length)
    return x, length, k


def burgers_initial(x: np.ndarray) -> np.ndarray:
    return -np.sin(np.pi * x / 8.0)


def kdv_initial(x: np.ndarray, kind: str = "sine") -> np.ndarray:
    if kind == "sine":
        return -np.sin(np.pi * x / 20.0)
    if kind == "exp_cos":
        return np.exp(-np.pi * (x / 30.0) ** 2) * np.cos(np.pi * x / 10.0)
    raise ValueError(f"Unknown KdV initial condition {kind!r}")


def ks_initial(x: np.ndarray) -> np.ndarray:
    return np.cos(2.0 * np.pi * x / 5.0) * (1.0 + np.sin(np.pi * x / 5.0))


def swift_hohenberg_initial(x: np.ndarray) -> np.ndarray:
    length = float(x[-1] - x[0] + (x[1] - x[0]))
    z = 2.0 * np.pi * (x - x[0]) / length
    envelope = 0.75 + 0.25 * np.cos(0.125 * z)
    return 0.08 * envelope * (
        np.cos(16.0 * z + 0.2)
        + 0.35 * np.cos(15.0 * z - 0.7)
        + 0.20 * np.sin(17.0 * z + 0.9)
    )


def allen_cahn_initial(x: np.ndarray) -> np.ndarray:
    return -0.2 * np.sin(2.0 * np.pi * x) + 0.8 * np.sin(5.0 * np.pi * x)


def allen_cahn_neurosym_initial(x: np.ndarray, seed: int = 2026) -> np.ndarray:
    length = 20.0
    rng = np.random.default_rng(seed)
    return (
        np.sin(2.0 * np.pi * x / length)
        + 0.5 * np.cos(4.0 * np.pi * x / length)
        + rng.uniform(0.0, 0.2, size=x.shape)
    )


def advection_diffusion_initial(x: np.ndarray) -> np.ndarray:
    config = get_config("advection_diffusion")
    center = float(config.params.get("x0", 0.25))
    sigma0 = float(config.params.get("sigma0", 0.05))
    return np.exp(-0.5 * ((x - center) / sigma0) ** 2)


def nagumo_initial(x: np.ndarray) -> np.ndarray:
    center = 28.0
    width = 2.5
    front = 0.5 * (1.0 - np.tanh((x - center) / width))
    shoulder = 0.08 * np.exp(-0.5 * ((x - 46.0) / 5.5) ** 2)
    return np.clip(front + shoulder, 0.0, 1.0)


def nonlinear_schrodinger_initial(x: np.ndarray) -> np.ndarray:
    def sech(z: np.ndarray) -> np.ndarray:
        return 1.0 / np.cosh(z)

    left = 1.00 * sech(1.00 * (x + 6.0)) * np.exp(0.75j * x)
    right = 0.85 * sech(0.85 * (x - 4.0)) * np.exp(-0.55j * x + 0.45j)
    pedestal = 0.08 * np.exp(-0.5 * (x / 9.0) ** 2) * np.exp(0.2j * np.sin(0.4 * x))
    return left + right + pedestal


def _edl_data_root() -> Path:
    return Path(__file__).resolve().parents[2] / "third_party_official" / "EDL" / "evaluation" / "data_new"


def _ensemble_sindy_nls_path() -> Path:
    return Path(__file__).resolve().parents[2] / "third_party_official" / "EnsembleSINDy" / "PDE-FIND" / "datasets" / "NLS.mat"


def lambda_omega_initial(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xx, yy = np.meshgrid(x, y, indexing="ij")
    r = np.sqrt(xx**2 + yy**2)
    angle = np.angle(xx + 1j * yy)
    u = np.tanh(r) * np.cos(angle - np.pi * r)
    v = np.tanh(r) * np.sin(angle - np.pi * r)
    return u, v


def gray_scott_initial(x: np.ndarray, y: np.ndarray, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    u = np.ones_like(xx)
    v = np.zeros_like(xx)
    cx = 0.5 * (x[0] + x[-1])
    cy = 0.5 * (y[0] + y[-1])
    sx = 0.12 * (x[-1] - x[0])
    sy = 0.12 * (y[-1] - y[0])
    spot = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    u -= 0.50 * spot
    v += 0.25 * spot
    u += 0.015 * rng.standard_normal(u.shape)
    v += 0.015 * rng.standard_normal(v.shape)
    return np.clip(u, 0.0, 1.2), np.clip(v, 0.0, 0.5)


def navier_stokes_vorticity_initial(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xx, yy = np.meshgrid(x, y, indexing="ij")
    omega = (
        np.sin(xx) * np.cos(yy)
        + 0.35 * np.cos(2.0 * xx + yy)
        - 0.25 * np.sin(xx - 2.0 * yy)
        + 0.20 * np.cos(3.0 * yy)
    )
    return omega - float(np.mean(omega))


def localized_lambda_omega_initial(
    config: PDEConfig,
    seed: int,
    region: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ax, bx, ay, by = config.domain  # type: ignore[misc]
    x = np.linspace(ax, bx, config.nx, endpoint=False)
    y = np.linspace(ay, by, config.ny, endpoint=False)  # type: ignore[arg-type]
    u0, v0 = lambda_omega_initial(x, y)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    if region is None:
        cx = rng.uniform(ax + 0.15 * (bx - ax), bx - 0.15 * (bx - ax))
        cy = rng.uniform(ay + 0.15 * (by - ay), by - 0.15 * (by - ay))
        sx = 0.10 * (bx - ax)
        sy = 0.10 * (by - ay)
    else:
        x0, x1, y0, y1 = region
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        sx = max((x1 - x0) / 2.5, 0.04 * (bx - ax))
        sy = max((y1 - y0) / 2.5, 0.04 * (by - ay))
    envelope = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    phase = rng.uniform(0.0, 2.0 * np.pi)
    perturb_u = 0.25 * np.cos(0.7 * xx + 0.5 * yy + phase) + rng.normal(0.0, 0.08, xx.shape)
    perturb_v = 0.25 * np.sin(0.6 * xx - 0.8 * yy + phase) + rng.normal(0.0, 0.08, xx.shape)
    return u0 + envelope * perturb_u, v0 + envelope * perturb_v


def localized_scalar_initial(config: PDEConfig, seed: int, region: tuple[float, float] | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b = config.domain  # type: ignore[misc]
    x = np.linspace(a, b, config.nx, endpoint=config.boundary != "periodic")
    if config.name == "viscous_burgers":
        base = burgers_initial(x)
    elif config.name == "kdv":
        base = kdv_initial(x, str(config.params.get("initial", "sine")))
    elif config.name == "allen_cahn":
        base = allen_cahn_initial(x)
    elif config.name == "kuramoto_sivashinsky":
        base = ks_initial(x)
    elif config.name == "swift_hohenberg":
        base = swift_hohenberg_initial(x)
    elif config.name == "advection_diffusion":
        base = advection_diffusion_initial(x)
    elif config.name == "nagumo_reaction_diffusion":
        base = nagumo_initial(x)
    else:
        raise ValueError(config.name)

    if region is None:
        center = rng.uniform(a + 0.2 * (b - a), b - 0.2 * (b - a))
        width = 0.12 * (b - a)
    else:
        center = 0.5 * (region[0] + region[1])
        width = max((region[1] - region[0]) / 2.5, 0.04 * (b - a))
    envelope = np.exp(-0.5 * ((x - center) / width) ** 2)
    zeta = 2.0 * np.pi * (x - a) / (b - a)
    perturb = (
        rng.normal(0.0, 0.35) * np.cos(zeta + rng.uniform(0, 2 * np.pi))
        + 0.25 * np.cos(2.0 * zeta + rng.uniform(0, 2 * np.pi))
        + 0.10 * np.sin(3.0 * zeta + rng.uniform(0, 2 * np.pi))
    )
    out = base + envelope * perturb
    if config.boundary == "dirichlet":
        out[0] = out[-1] = -1.0
    if config.boundary == "neumann":
        out[0] = out[1]
        out[-1] = out[-2]
    return out


def simulate_burgers(initial: np.ndarray | None = None) -> dict:
    config = get_config("viscous_burgers")
    x, _, k = _scalar_periodic_x(config)
    u0 = burgers_initial(x) if initial is None else np.asarray(initial, dtype=float)
    nu = config.params["nu"]
    linear = -nu * k**2
    coeffs = etdrk4_coefficients(linear, config.dt)

    def nonlinear(vhat):
        u = np.fft.ifft(vhat).real
        return -0.5j * k * np.fft.fft(u**2)

    return _integrate_scalar_spectral(config, x, u0, coeffs, nonlinear)


def simulate_kdv(initial: np.ndarray | None = None) -> dict:
    config = get_config("kdv")
    x, _, k = _scalar_periodic_x(config)
    u0 = kdv_initial(x, str(config.params.get("initial", "sine"))) if initial is None else np.asarray(initial, dtype=float)
    linear = 1j * k**3
    coeffs = etdrk4_coefficients(linear, config.dt)

    def nonlinear(vhat):
        u = np.fft.ifft(vhat).real
        return -0.5j * k * np.fft.fft(u**2)

    return _integrate_scalar_spectral(config, x, u0, coeffs, nonlinear)


def simulate_ks(initial: np.ndarray | None = None) -> dict:
    config = get_config("kuramoto_sivashinsky")
    x, _, q = _scalar_periodic_x(config)
    u0 = ks_initial(x) if initial is None else np.asarray(initial, dtype=float)
    linear = q**2 - q**4
    coeffs = etdrk4_coefficients(linear, config.dt)

    def nonlinear(vhat):
        u = np.fft.ifft(vhat).real
        return -0.5j * q * np.fft.fft(u**2)

    return _integrate_scalar_spectral(config, x, u0, coeffs, nonlinear)


def simulate_swift_hohenberg(initial: np.ndarray | None = None) -> dict:
    config = get_config("swift_hohenberg")
    x, _, k = _scalar_periodic_x(config)
    u0 = swift_hohenberg_initial(x) if initial is None else np.asarray(initial, dtype=float)
    r = float(config.params["r"])
    linear = (r - 1.0) + 2.0 * k**2 - k**4
    coeffs = etdrk4_coefficients(linear, config.dt)
    dealias = np.abs(k) <= (2.0 / 3.0) * np.max(np.abs(k))

    def nonlinear(vhat):
        u = np.fft.ifft(vhat).real
        out = -np.fft.fft(u**3)
        out[~dealias] = 0.0
        return out

    return _integrate_scalar_spectral(config, x, u0, coeffs, nonlinear)


def _integrate_scalar_spectral(config: PDEConfig, x: np.ndarray, u0: np.ndarray, coeffs, nonlinear: Callable) -> dict:
    uhat = np.fft.fft(u0)
    saved = np.empty((config.n_saved, config.nx), dtype=np.float64)
    saved[0] = u0
    save_idx = 1
    for step in range(1, config.n_steps + 1):
        uhat = etdrk4_step(uhat, nonlinear, coeffs)
        if step % config.save_every == 0:
            saved[save_idx] = np.fft.ifft(uhat).real
            save_idx += 1
    return {"x": x, "t": _saved_times(config), "u": saved}


def simulate_allen_cahn(initial: np.ndarray | None = None) -> dict:
    config = get_config("allen_cahn")
    x, _, k = _scalar_periodic_x(config)
    u0 = allen_cahn_initial(x) if initial is None else np.asarray(initial, dtype=float)
    epsilon = float(config.params["epsilon"])
    linear = -epsilon * k**2
    coeffs = etdrk4_coefficients(linear, config.dt)

    def nonlinear(vhat):
        u = np.fft.ifft(vhat).real
        return np.fft.fft(u - u**3)

    return _integrate_scalar_spectral(config, x, u0, coeffs, nonlinear)


def simulate_allen_cahn_neurosym(initial: np.ndarray | None = None) -> dict:
    config = get_config("allen_cahn_neurosym")
    x, _, k = _scalar_periodic_x(config)
    u0 = allen_cahn_neurosym_initial(x) if initial is None else np.asarray(initial, dtype=float)
    diffusion = float(config.params["D"])
    reaction = float(config.params["R"])

    def rhs(_time: float, y: np.ndarray) -> np.ndarray:
        lap = np.fft.ifft(-(k**2) * np.fft.fft(y)).real
        return diffusion * lap + reaction * (y - y**3)

    t_eval = _saved_times(config)
    sol = solve_ivp(
        rhs,
        (float(t_eval[0]), float(t_eval[-1])),
        u0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-8,
    )
    if not sol.success:
        raise RuntimeError(f"Allen-Cahn NeuroSym solve_ivp failed: {sol.message}")
    return {"x": x, "t": t_eval, "u": sol.y.T}


def _neumann_laplacian(n: int, dx: float) -> sparse.csr_matrix:
    main = -2.0 * np.ones(n)
    off = np.ones(n - 1)
    mat = sparse.diags([off, main, off], [-1, 0, 1], format="lil")
    mat[0, 1] = 2.0
    mat[-1, -2] = 2.0
    return (mat / dx**2).tocsr()


def _neumann_upwind(n: int, dx: float) -> sparse.csr_matrix:
    mat = sparse.lil_matrix((n, n))
    for i in range(1, n):
        mat[i, i] = 1.0 / dx
        mat[i, i - 1] = -1.0 / dx
    mat[0, 0] = 0.0
    return mat.tocsr()


def simulate_advection_diffusion(initial: np.ndarray | None = None) -> dict:
    if initial is not None:
        raise ValueError("advection_diffusion uses an analytic benchmark trajectory; custom initial data are not supported.")
    config = get_config("advection_diffusion")
    a, b = config.domain  # type: ignore[misc]
    x = np.linspace(a, b, config.nx, endpoint=True, dtype=np.float64)
    t = _saved_times(config).astype(np.float64)
    c = float(config.params["c"])
    diffusion = float(config.params["D"])
    center0 = float(config.params["x0"])
    sigma0 = float(config.params["sigma0"])
    variance = sigma0**2 + 2.0 * diffusion * t[:, None]
    center = center0 + c * t[:, None]
    amplitude = sigma0 / np.sqrt(variance)
    u = amplitude * np.exp(-0.5 * ((x[None, :] - center) ** 2) / variance)
    return {"x": x, "t": t, "u": u.astype(np.float64)}


def simulate_chafee_infante(initial: np.ndarray | None = None) -> dict:
    if initial is not None:
        raise ValueError("chafee_infante uses the published EDL/LLM4ED data grid; custom initial data are not supported.")
    root = _edl_data_root()
    u_xt = np.load(root / "chafee_infante_CI.npy").astype(np.float64)
    x = np.load(root / "chafee_infante_x.npy").astype(np.float64).reshape(-1)
    t = np.load(root / "chafee_infante_t.npy").astype(np.float64).reshape(-1)
    return {"x": x, "t": t, "u": u_xt.T}


def simulate_fisher_kpp_llm4ed(initial: np.ndarray | None = None) -> dict:
    if initial is not None:
        raise ValueError("fisher_kpp_llm4ed uses the published EDL/LLM4ED data grid; custom initial data are not supported.")
    data = sio.loadmat(_edl_data_root() / "fisher_nonlin_groundtruth.mat")
    x = np.squeeze(data["x"])[1:-1].reshape(-1)[3:-3].astype(np.float64)
    t = np.squeeze(data["t"])[1:-1].reshape(-1)[3:-3].astype(np.float64)
    # This slicing mirrors EDL/evaluation/load_data.py for the Fisher benchmark.
    u_xt = data["U"][3:-3, 3:-3][1:-1, 1:-1].T.astype(np.float64)
    return {"x": x, "t": t, "u": u_xt.T}


def simulate_biological_transport(initial: np.ndarray | None = None) -> dict:
    if initial is not None:
        raise ValueError("biological_transport uses the published Lagergren nonlinear Fisher--KPP grid; custom initial data are not supported.")
    data = sio.loadmat(_edl_data_root() / "fisher_nonlin_groundtruth.mat")
    x = np.squeeze(data["x"])[1:-1].astype(np.float64)
    t = np.squeeze(data["t"])[1:-1].astype(np.float64)
    u = np.asarray(data["U"], dtype=np.float64)[1:-1, 1:-1]
    return {"x": x, "t": t, "u": u}


def simulate_nagumo_reaction_diffusion(initial: np.ndarray | None = None) -> dict:
    config = get_config("nagumo_reaction_diffusion")
    a, b = config.domain  # type: ignore[misc]
    x = np.linspace(a, b, config.nx, endpoint=True, dtype=np.float64)
    dx = float(x[1] - x[0])
    u = nagumo_initial(x) if initial is None else np.asarray(initial, dtype=np.float64)
    diffusion = float(config.params["D"])
    rate = float(config.params["k"])
    threshold = float(config.params["a"])
    saved = np.empty((config.n_saved, config.nx), dtype=np.float64)
    saved[0] = u
    save_idx = 1

    def rhs(field: np.ndarray) -> np.ndarray:
        lap = np.empty_like(field)
        lap[1:-1] = (field[:-2] - 2.0 * field[1:-1] + field[2:]) / dx**2
        lap[0] = 2.0 * (field[1] - field[0]) / dx**2
        lap[-1] = 2.0 * (field[-2] - field[-1]) / dx**2
        reaction = rate * field * (1.0 - field) * (field - threshold)
        return diffusion * lap + reaction

    for step in range(1, config.n_steps + 1):
        # Classical fourth-order Runge--Kutta on the semi-discrete finite-difference system.
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * config.dt * k1)
        k3 = rhs(u + 0.5 * config.dt * k2)
        k4 = rhs(u + config.dt * k3)
        u = u + (config.dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        u = np.clip(u, -0.05, 1.05)
        if step % config.save_every == 0:
            saved[save_idx] = u
            save_idx += 1
    return {"x": x, "t": _saved_times(config), "u": saved}


def simulate_nonlinear_schrodinger_split_step(initial: np.ndarray | None = None) -> dict:
    config = get_config("nonlinear_schrodinger")
    x, length, k = _scalar_periodic_x(config)
    psi = nonlinear_schrodinger_initial(x) if initial is None else np.asarray(initial, dtype=np.complex128)
    linear = np.exp(-0.5j * (k**2) * config.dt)
    saved = np.empty((config.n_saved, 2, config.nx), dtype=np.float64)
    saved[0, 0] = psi.real
    saved[0, 1] = psi.imag
    save_idx = 1
    for step in range(1, config.n_steps + 1):
        psi = psi * np.exp(0.5j * np.abs(psi) ** 2 * config.dt)
        phat = np.fft.fft(psi)
        psi = np.fft.ifft(linear * phat)
        psi = psi * np.exp(0.5j * np.abs(psi) ** 2 * config.dt)
        if step % config.save_every == 0:
            saved[save_idx, 0] = psi.real
            saved[save_idx, 1] = psi.imag
            save_idx += 1
    return {"x": x, "t": _saved_times(config), "uv": saved}


def simulate_nonlinear_schrodinger(initial: np.ndarray | None = None) -> dict:
    if initial is not None:
        return simulate_nonlinear_schrodinger_split_step(initial=initial)
    path = _ensemble_sindy_nls_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Brunton/Rudy NLS benchmark file: {path}. "
            "Download NLS.mat from the EnsembleSINDy PDE-FIND datasets directory."
        )
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    u = np.asarray(np.asarray(mat["U_exact"], dtype=object)[0], dtype=np.float64).T
    v = np.asarray(np.asarray(mat["U_exact"], dtype=object)[1], dtype=np.float64).T
    x = np.asarray(mat["x"], dtype=np.float64).reshape(-1)
    t = np.asarray(mat["t"], dtype=np.float64).reshape(-1)
    return {"x": x, "t": t, "uv": np.stack([u, v], axis=1)}


def simulate_gray_scott(initial: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    config = get_config("gray_scott")
    ax, bx, ay, by = config.domain  # type: ignore[misc]
    x = np.linspace(ax, bx, config.nx, endpoint=False)
    y = np.linspace(ay, by, config.ny, endpoint=False)  # type: ignore[arg-type]
    u0, v0 = gray_scott_initial(x, y) if initial is None else initial
    kx = periodic_wavenumbers(config.nx, bx - ax)
    ky = periodic_wavenumbers(config.ny or config.nx, by - ay)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    k2 = kxx**2 + kyy**2
    du = float(config.params["D_u"])
    dv = float(config.params["D_v"])
    coeff_u = etdrk4_coefficients(-du * k2, config.dt)
    coeff_v = etdrk4_coefficients(-dv * k2, config.dt)
    uh = np.fft.fftn(u0)
    vh = np.fft.fftn(v0)
    saved = np.empty((config.n_saved, 2, config.nx, config.ny or config.nx), dtype=np.float32)
    saved[0, 0] = u0
    saved[0, 1] = v0
    save_idx = 1
    feed = float(config.params["F"])
    kill = float(config.params["k"])

    def nonlinear_pair(uhat, vhat):
        u = np.fft.ifftn(uhat).real
        v = np.fft.ifftn(vhat).real
        uvv = u * v**2
        nu = -uvv + feed * (1.0 - u)
        nv = uvv - (feed + kill) * v
        return np.fft.fftn(nu), np.fft.fftn(nv)

    eu, e2u, qu, f1u, f2u, f3u = coeff_u
    ev, e2v, qv, f1v, f2v, f3v = coeff_v
    for step in range(1, config.n_steps + 1):
        nuh, nvh = nonlinear_pair(uh, vh)
        au = e2u * uh + qu * nuh
        av = e2v * vh + qv * nvh
        nau, nav = nonlinear_pair(au, av)
        bu = e2u * uh + qu * nau
        bv = e2v * vh + qv * nav
        nbu, nbv = nonlinear_pair(bu, bv)
        cu = e2u * au + qu * (2.0 * nbu - nuh)
        cv = e2v * av + qv * (2.0 * nbv - nvh)
        ncu, ncv = nonlinear_pair(cu, cv)
        uh = eu * uh + f1u * nuh + 2.0 * f2u * (nau + nbu) + f3u * ncu
        vh = ev * vh + f1v * nvh + 2.0 * f2v * (nav + nbv) + f3v * ncv
        if step % config.save_every == 0:
            saved[save_idx, 0] = np.fft.ifftn(uh).real
            saved[save_idx, 1] = np.fft.ifftn(vh).real
            save_idx += 1
    return {"x": x, "y": y, "t": _saved_times(config), "uv": saved}


def simulate_lambda_omega(initial: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    config = get_config("lambda_omega")
    ax, bx, ay, by = config.domain  # type: ignore[misc]
    x = np.linspace(ax, bx, config.nx, endpoint=False)
    y = np.linspace(ay, by, config.ny, endpoint=False)  # type: ignore[arg-type]
    u0, v0 = lambda_omega_initial(x, y) if initial is None else initial
    kx = periodic_wavenumbers(config.nx, bx - ax)
    ky = periodic_wavenumbers(config.ny or config.nx, by - ay)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    D = config.params["D"]
    linear = -D * (kxx**2 + kyy**2)
    coeffs = etdrk4_coefficients(linear, config.dt)
    uh = np.fft.fftn(u0)
    vh = np.fft.fftn(v0)
    saved = np.empty((config.n_saved, 2, config.nx, config.ny or config.nx), dtype=np.float32)
    saved[0, 0] = u0
    saved[0, 1] = v0
    save_idx = 1

    def nonlinear_pair(uhat, vhat):
        u = np.fft.ifftn(uhat).real
        v = np.fft.ifftn(vhat).real
        q = u**2 + v**2
        nu = (1.0 - q) * u + q * v
        nv = -q * u + (1.0 - q) * v
        return np.fft.fftn(nu), np.fft.fftn(nv)

    e, e2, qcoef, f1, f2, f3 = coeffs
    for step in range(1, config.n_steps + 1):
        nuh, nvh = nonlinear_pair(uh, vh)
        au = e2 * uh + qcoef * nuh
        av = e2 * vh + qcoef * nvh
        nau, nav = nonlinear_pair(au, av)
        bu = e2 * uh + qcoef * nau
        bv = e2 * vh + qcoef * nav
        nbu, nbv = nonlinear_pair(bu, bv)
        cu = e2 * au + qcoef * (2.0 * nbu - nuh)
        cv = e2 * av + qcoef * (2.0 * nbv - nvh)
        ncu, ncv = nonlinear_pair(cu, cv)
        uh = e * uh + f1 * nuh + 2.0 * f2 * (nau + nbu) + f3 * ncu
        vh = e * vh + f1 * nvh + 2.0 * f2 * (nav + nbv) + f3 * ncv
        if step % config.save_every == 0:
            saved[save_idx, 0] = np.fft.ifftn(uh).real
            saved[save_idx, 1] = np.fft.ifftn(vh).real
            save_idx += 1
    return {"x": x, "y": y, "t": _saved_times(config), "uv": saved}


def simulate_navier_stokes_vorticity(initial: np.ndarray | None = None) -> dict:
    config = get_config("navier_stokes_vorticity")
    ax, bx, ay, by = config.domain  # type: ignore[misc]
    x = np.linspace(ax, bx, config.nx, endpoint=False)
    y = np.linspace(ay, by, config.ny, endpoint=False)  # type: ignore[arg-type]
    omega0 = navier_stokes_vorticity_initial(x, y) if initial is None else np.asarray(initial, dtype=float)
    kx = periodic_wavenumbers(config.nx, bx - ax)
    ky = periodic_wavenumbers(config.ny or config.nx, by - ay)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    k2 = kxx**2 + kyy**2
    nu = config.params["nu"]
    linear = -nu * k2
    coeffs = etdrk4_coefficients(linear, config.dt)
    wh = np.fft.fftn(omega0)
    saved = np.empty((config.n_saved, config.nx, config.ny or config.nx), dtype=np.float32)
    saved[0] = omega0.astype(np.float32)
    save_idx = 1

    def nonlinear(vhat):
        psi_hat = np.zeros_like(vhat)
        nonzero = k2 > 0
        psi_hat[nonzero] = vhat[nonzero] / k2[nonzero]
        vel_u = np.fft.ifftn(1j * kyy * psi_hat).real
        vel_v = np.fft.ifftn(-1j * kxx * psi_hat).real
        omega_x = np.fft.ifftn(1j * kxx * vhat).real
        omega_y = np.fft.ifftn(1j * kyy * vhat).real
        adv = vel_u * omega_x + vel_v * omega_y
        return -np.fft.fftn(adv)

    for step in range(1, config.n_steps + 1):
        wh = etdrk4_step(wh, nonlinear, coeffs)
        wh[0, 0] = 0.0
        if step % config.save_every == 0:
            saved[save_idx] = np.fft.ifftn(wh).real.astype(np.float32)
            save_idx += 1
    return {"x": x, "y": y, "t": _saved_times(config), "omega": saved}


SIMULATORS: dict[str, Callable[..., dict]] = {
    "viscous_burgers": simulate_burgers,
    "kdv": simulate_kdv,
    "allen_cahn": simulate_allen_cahn,
    "allen_cahn_neurosym": simulate_allen_cahn_neurosym,
    "kuramoto_sivashinsky": simulate_ks,
    "swift_hohenberg": simulate_swift_hohenberg,
    "advection_diffusion": simulate_advection_diffusion,
    "chafee_infante": simulate_chafee_infante,
    "fisher_kpp_llm4ed": simulate_fisher_kpp_llm4ed,
    "biological_transport": simulate_biological_transport,
    "nagumo_reaction_diffusion": simulate_nagumo_reaction_diffusion,
    "nonlinear_schrodinger": simulate_nonlinear_schrodinger,
    "gray_scott": simulate_gray_scott,
    "lambda_omega": simulate_lambda_omega,
    "navier_stokes_vorticity": simulate_navier_stokes_vorticity,
}


def add_noise(payload: dict, config: PDEConfig, sigma: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = dict(payload)
    if config.name in {"lambda_omega", "nonlinear_schrodinger", "gray_scott"}:
        arr = np.asarray(payload["uv"], dtype=np.float64)
        noisy = arr.copy()
        for comp in range(arr.shape[1]):
            scale = sigma * float(np.std(arr[:, comp]))
            noisy[:, comp] += scale * rng.standard_normal(arr[:, comp].shape)
        out["uv_noisy"] = noisy.astype(np.float32)
    elif config.name == "navier_stokes_vorticity":
        arr = np.asarray(payload["omega"], dtype=np.float64)
        scale = sigma * float(np.std(arr))
        noisy = arr + scale * rng.standard_normal(arr.shape)
        noisy -= np.mean(noisy, axis=(1, 2), keepdims=True)
        out["omega_noisy"] = noisy.astype(np.float32)
    else:
        arr = np.asarray(payload["u"], dtype=np.float64)
        scale = sigma * float(np.std(arr))
        noisy = arr + scale * rng.standard_normal(arr.shape)
        out["u_noisy"] = noisy.astype(np.float32)
    out["noise_sigma"] = np.array(float(sigma))
    out["noise_seed"] = np.array(int(seed))
    return out


def generate_default(name: str, output_root: Path, sigma: float = 0.30, seed: int = 2026) -> Path:
    config = get_config(name)
    payload = SIMULATORS[name]()
    payload = add_noise(payload, config, sigma=sigma, seed=seed)
    out = output_root / "data" / name / f"{name}_default.npz"
    _save_npz(out, config, payload)
    return out


def generate_acquisition_payload(
    name: str,
    seed: int,
    region: tuple[float, float] | tuple[float, float, float, float] | None = None,
    sigma: float = 0.30,
) -> dict:
    config = get_config(name)
    if config.name == "lambda_omega":
        initial = localized_lambda_omega_initial(config, seed, region if region is None or len(region) == 4 else None)  # type: ignore[arg-type]
    elif config.name == "navier_stokes_vorticity":
        initial = None
    else:
        initial = localized_scalar_initial(config, seed, region if region is None or len(region) == 2 else None)  # type: ignore[arg-type]
    payload = SIMULATORS[name](initial=initial)
    return add_noise(payload, config, sigma=sigma, seed=seed + 104729)


def append_trajectory_payload(cumulative: dict, new_payload: dict, config: PDEConfig) -> dict:
    out = dict(cumulative)
    if config.name in {"lambda_omega", "nonlinear_schrodinger", "gray_scott"}:
        for key in ("uv", "uv_noisy"):
            base = np.asarray(out[key])
            new = np.asarray(new_payload[key])
            if base.ndim == 4:
                base = base[None, ...]
            if new.ndim == 4:
                new = new[None, ...]
            out[key] = np.concatenate([base, new], axis=0)
    elif config.name == "navier_stokes_vorticity":
        for key in ("omega", "omega_noisy"):
            base = np.asarray(out[key])
            new = np.asarray(new_payload[key])
            if base.ndim == 3:
                base = base[None, ...]
            if new.ndim == 3:
                new = new[None, ...]
            out[key] = np.concatenate([base, new], axis=0)
    else:
        for key in ("u", "u_noisy"):
            base = np.asarray(out[key])
            new = np.asarray(new_payload[key])
            if base.ndim == 2:
                base = base[None, ...]
            if new.ndim == 2:
                new = new[None, ...]
            out[key] = np.concatenate([base, new], axis=0)
    out["n_trajectories"] = np.array(int(trajectory_count(out, config)))
    return out


def trajectory_count(payload: dict, config: PDEConfig) -> int:
    if config.name in {"lambda_omega", "nonlinear_schrodinger", "gray_scott"}:
        arr = np.asarray(payload["uv"])
        return int(arr.shape[0]) if arr.ndim == 5 else 1
    if config.name == "navier_stokes_vorticity":
        arr = np.asarray(payload["omega"])
        return int(arr.shape[0]) if arr.ndim == 4 else 1
    arr = np.asarray(payload["u"])
    return int(arr.shape[0]) if arr.ndim == 3 else 1
