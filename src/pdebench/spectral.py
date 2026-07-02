from __future__ import annotations

import numpy as np


def periodic_wavenumbers(n: int, length: float) -> np.ndarray:
    return 2.0 * np.pi * np.fft.fftfreq(n, d=length / n)


def etdrk4_coefficients(linear: np.ndarray, dt: float, m: int = 32):
    """Kassam--Trefethen contour-mean ETDRK4 coefficients."""
    linear = np.asarray(linear, dtype=np.complex128)
    r = np.exp(1j * np.pi * (np.arange(1, m + 1) - 0.5) / m)
    lr = dt * linear[..., None] + r
    e = np.exp(dt * linear)
    e2 = np.exp(dt * linear / 2.0)
    q = dt * np.mean((np.exp(lr / 2.0) - 1.0) / lr, axis=-1)
    f1 = dt * np.mean((-4.0 - lr + np.exp(lr) * (4.0 - 3.0 * lr + lr**2)) / lr**3, axis=-1)
    f2 = dt * np.mean((2.0 + lr + np.exp(lr) * (-2.0 + lr)) / lr**3, axis=-1)
    f3 = dt * np.mean((-4.0 - 3.0 * lr - lr**2 + np.exp(lr) * (4.0 - lr)) / lr**3, axis=-1)
    return e, e2, q, f1, f2, f3


def etdrk4_step(v: np.ndarray, nonlinear, coeffs):
    e, e2, q, f1, f2, f3 = coeffs
    nv = nonlinear(v)
    a = e2 * v + q * nv
    na = nonlinear(a)
    b = e2 * v + q * na
    nb = nonlinear(b)
    c = e2 * a + q * (2.0 * nb - nv)
    nc = nonlinear(c)
    return e * v + f1 * nv + 2.0 * f2 * (na + nb) + f3 * nc

