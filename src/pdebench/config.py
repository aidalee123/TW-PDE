from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PDEConfig:
    name: str
    display_name: str
    equation: str
    kind: str
    domain: tuple[float, float] | tuple[float, float, float, float]
    nx: int
    ny: int | None
    dt: float
    t_final: float
    save_dt: float
    boundary: str
    true_support: tuple[str, ...]
    weak_support: tuple[int, ...]
    weak_stride: tuple[int, ...]
    params: dict[str, float] = field(default_factory=dict)

    @property
    def save_every(self) -> int:
        return int(round(self.save_dt / self.dt))

    @property
    def n_steps(self) -> int:
        return int(round(self.t_final / self.dt))

    @property
    def n_saved(self) -> int:
        return self.n_steps // self.save_every + 1


CONFIGS: dict[str, PDEConfig] = {
    "viscous_burgers": PDEConfig(
        name="viscous_burgers",
        display_name="Viscous Burgers",
        equation="u_t=-u u_x+0.1 u_xx",
        kind="scalar_periodic",
        domain=(-8.0, 8.0),
        nx=256,
        ny=None,
        dt=1e-3,
        t_final=10.0,
        save_dt=0.05,
        boundary="periodic",
        true_support=("u ux", "uxx"),
        weak_support=(10, 10),
        weak_stride=(8, 5),
        params={"nu": 0.1, "source_protocol": "PDE-LEARN", "grid_lines_x": 257.0, "grid_lines_t": 201.0},
    ),
    "kdv": PDEConfig(
        name="kdv",
        display_name="Korteweg--de Vries",
        equation="u_t=-u u_x-u_xxx",
        kind="scalar_periodic",
        domain=(-20.0, 20.0),
        nx=256,
        ny=None,
        dt=0.01,
        t_final=40.0,
        save_dt=0.2,
        boundary="periodic",
        true_support=("u ux", "uxxx"),
        weak_support=(8, 8),
        weak_stride=(6, 4),
        params={"initial": "sine", "source_protocol": "PDE-LEARN", "grid_lines_x": 257.0, "grid_lines_t": 201.0},
    ),
    "allen_cahn": PDEConfig(
        name="allen_cahn",
        display_name="Allen--Cahn",
        equation="u_t=0.003 u_xx+u-u^3",
        kind="scalar_periodic",
        domain=(-20.0, 20.0),
        nx=257,
        ny=None,
        dt=0.01,
        t_final=40.0,
        save_dt=0.2,
        boundary="periodic",
        true_support=("u", "u^3", "uxx"),
        weak_support=(10, 10),
        weak_stride=(8, 5),
        params={"epsilon": 0.003, "source_protocol": "PDE-LEARN", "grid_lines_x": 257.0, "grid_lines_t": 201.0},
    ),
    "kuramoto_sivashinsky": PDEConfig(
        name="kuramoto_sivashinsky",
        display_name="Kuramoto--Sivashinsky",
        equation="u_t=-u u_x-u_xx-u_xxxx",
        kind="scalar_periodic",
        domain=(-5.0, 5.0),
        nx=256,
        ny=None,
        dt=1e-3,
        t_final=5.0,
        save_dt=0.025,
        boundary="periodic",
        true_support=("u ux", "uxx", "uxxxx"),
        weak_support=(60, 8),
        weak_stride=(16, 4),
        params={"source_protocol": "PDE-LEARN", "grid_lines_x": 256.0, "grid_lines_t": 201.0},
    ),
    "swift_hohenberg": PDEConfig(
        name="swift_hohenberg",
        display_name="Swift--Hohenberg",
        equation="u_t=(r-1)u-2u_xx-u_xxxx-u^3, r=0.5",
        kind="scalar_periodic",
        domain=(0.0, 64.0 * 3.141592653589793),
        nx=256,
        ny=None,
        dt=0.01,
        t_final=80.0,
        save_dt=0.5,
        boundary="periodic",
        true_support=("u", "u^3", "uxx", "uxxxx"),
        weak_support=(32, 10),
        weak_stride=(16, 5),
        params={
            "r": 0.5,
            "source_protocol": "Swift--Hohenberg pattern formation; Fourier pseudospectral ETDRK4",
            "grid_lines_x": 256.0,
            "grid_lines_t": 201.0,
        },
    ),
    "advection_diffusion": PDEConfig(
        name="advection_diffusion",
        display_name="Advection--diffusion",
        equation="u_t=-0.8 u_x+0.01 u_xx",
        kind="scalar_analytic_transport",
        domain=(0.0, 1.0),
        nx=101,
        ny=None,
        dt=1.0 / 299.0,
        t_final=1.0,
        save_dt=1.0 / 299.0,
        boundary="nonperiodic",
        true_support=("ux", "uxx"),
        weak_support=(8, 10),
        weak_stride=(8, 8),
        params={
            "c": 0.8,
            "D": 0.01,
            "x0": 0.10,
            "sigma0": 0.05,
            "source_protocol": "Lagergren biological-transport diffusion-advection protocol",
            "grid_lines_x": 101.0,
            "grid_lines_t": 300.0,
        },
    ),
    "chafee_infante": PDEConfig(
        name="chafee_infante",
        display_name="Chafee--Infante",
        equation="u_t=u_xx-u+u^3",
        kind="scalar_published_grid",
        domain=(0.0, 3.0),
        nx=301,
        ny=None,
        dt=0.002,
        t_final=0.5,
        save_dt=0.002,
        boundary="dirichlet",
        true_support=("uxx", "u", "u^3"),
        weak_support=(8, 10),
        weak_stride=(8, 8),
        params={
            "source_protocol": "LLM4ED/EDL",
            "grid_lines_x": 301.0,
            "grid_lines_t": 200.0,
            "observed_t_start": 0.1,
            "observed_t_end": 0.498,
        },
    ),
    "fisher_kpp_llm4ed": PDEConfig(
        name="fisher_kpp_llm4ed",
        display_name="Fisher--KPP",
        equation="u_t=0.02 u u_xx+0.02 ux^2+10 u-10 u^2",
        kind="scalar_published_grid",
        domain=(-1.0, 1.0),
        nx=193,
        ny=None,
        dt=0.01,
        t_final=1.0,
        save_dt=0.01,
        boundary="dirichlet",
        true_support=("u uxx", "ux^2", "u", "u^2"),
        weak_support=(8, 10),
        weak_stride=(8, 8),
        params={"source_protocol": "LLM4ED/EDL", "grid_lines_x": 199.0, "grid_lines_t": 99.0},
    ),
    "biological_transport": PDEConfig(
        name="biological_transport",
        display_name="Biological transport",
        equation="u_t=0.02 u u_xx+0.02 ux^2+10 u-10 u^2",
        kind="scalar_published_grid",
        domain=(-0.99, 0.99),
        nx=199,
        ny=None,
        dt=0.01,
        t_final=0.98,
        save_dt=0.01,
        boundary="nonperiodic",
        true_support=("u uxx", "ux^2", "u", "u^2"),
        weak_support=(16, 12),
        weak_stride=(8, 6),
        params={
            "D": 0.02,
            "r": 10.0,
            "source_protocol": "Lagergren biological-transport nonlinear Fisher--KPP protocol",
            "grid_lines_x": 199.0,
            "grid_lines_t": 99.0,
        },
    ),
    "nagumo_reaction_diffusion": PDEConfig(
        name="nagumo_reaction_diffusion",
        display_name="Nagumo reaction--diffusion",
        equation="u_t=D u_xx+k u(1-u)(u-a), D=1, k=1, a=0.25",
        kind="scalar_neumann",
        domain=(0.0, 100.0),
        nx=256,
        ny=None,
        dt=0.01,
        t_final=50.0,
        save_dt=0.25,
        boundary="neumann",
        true_support=("uxx", "u", "u^2", "u^3"),
        weak_support=(8, 10),
        weak_stride=(8, 6),
        params={
            "D": 1.0,
            "k": 1.0,
            "a": 0.25,
            "source_protocol": "Bistable Nagumo reaction--diffusion front; second-order finite differences with Neumann boundaries",
            "grid_lines_x": 256.0,
            "grid_lines_t": 201.0,
        },
    ),
    "nonlinear_schrodinger": PDEConfig(
        name="nonlinear_schrodinger",
        display_name="Nonlinear Schrödinger",
        equation="u_t=0.5 v_xx+u^2 v+v^3; v_t=-0.5 u_xx-u^3-u v^2",
        kind="complex_periodic",
        domain=(-5.0, 5.0),
        nx=256,
        ny=None,
        dt=3.141592653589793 / 250.0,
        t_final=3.141592653589793,
        save_dt=3.141592653589793 / 250.0,
        boundary="periodic",
        true_support=("u_eq:vxx", "u_eq:u^2 v", "u_eq:v^3", "v_eq:uxx", "v_eq:u^3", "v_eq:u v^2"),
        weak_support=(10, 10),
        weak_stride=(8, 5),
        params={
            "source_protocol": "Brunton/Rudy PDE-FIND nonlinear Schrödinger data used by Weak-PDE-Net",
            "grid_lines_x": 256.0,
            "grid_lines_t": 251.0,
        },
    ),
    "gray_scott": PDEConfig(
        name="gray_scott",
        display_name="Gray--Scott reaction--diffusion",
        equation="u_t=D_u Lap u-u v^2+F(1-u); v_t=D_v Lap v+u v^2-(F+k)v",
        kind="gray_scott_periodic",
        domain=(0.0, 64.0, 0.0, 64.0),
        nx=64,
        ny=64,
        dt=1.0,
        t_final=5000.0,
        save_dt=50.0,
        boundary="periodic",
        true_support=(
            "u_eq:uxx",
            "u_eq:uyy",
            "u_eq:u v^2",
            "u_eq:1",
            "u_eq:u",
            "v_eq:vxx",
            "v_eq:vyy",
            "v_eq:u v^2",
            "v_eq:v",
        ),
        weak_support=(4, 4, 5),
        weak_stride=(8, 8, 4),
        params={
            "D_u": 0.16,
            "D_v": 0.08,
            "F": 0.04,
            "k": 0.06,
            "source_protocol": "Gray--Scott reaction--diffusion pattern formation; Fourier pseudospectral ETDRK4",
            "grid_lines_x": 64.0,
            "grid_lines_y": 64.0,
            "grid_lines_t": 101.0,
        },
    ),
    "allen_cahn_neurosym": PDEConfig(
        name="allen_cahn_neurosym",
        display_name="Allen--Cahn (NeuroSym-BO)",
        equation="u_t=0.1 u_xx+5 u-5 u^3",
        kind="scalar_periodic",
        domain=(-10.0, 10.0),
        nx=256,
        ny=None,
        dt=1e-3,
        t_final=10.0,
        save_dt=0.05,
        boundary="periodic",
        true_support=("uxx", "u", "u^3"),
        weak_support=(10, 10),
        weak_stride=(8, 8),
        params={"D": 0.1, "R": 5.0, "source_protocol": "NeuroSym-BO", "grid_lines_x": 256.0, "grid_lines_t": 201.0},
    ),
    "lambda_omega": PDEConfig(
        name="lambda_omega",
        display_name="lambda--omega reaction--diffusion",
        equation="u_t=D Lap u+(1-Q)u+Qv; v_t=D Lap v-Qu+(1-Q)v",
        kind="lambda_omega_periodic",
        domain=(-10.0, 10.0, -10.0, 10.0),
        nx=128,
        ny=128,
        dt=1e-3,
        t_final=10.0,
        save_dt=0.05,
        boundary="periodic",
        true_support=(
            "u_eq:lap u",
            "u_eq:u",
            "u_eq:u^3",
            "u_eq:u v^2",
            "u_eq:u^2 v",
            "u_eq:v^3",
            "v_eq:lap v",
            "v_eq:v",
            "v_eq:u^2 v",
            "v_eq:v^3",
            "v_eq:u^3",
            "v_eq:u v^2",
        ),
        weak_support=(4, 4, 6),
        weak_stride=(8, 8, 4),
        params={"D": 0.1},
    ),
    "navier_stokes_vorticity": PDEConfig(
        name="navier_stokes_vorticity",
        display_name="Vorticity Navier--Stokes",
        equation="omega_t=-u omega_x-v omega_y+0.01 omega_xx+0.01 omega_yy",
        kind="navier_stokes_vorticity_periodic",
        domain=(0.0, 2.0 * 3.141592653589793, 0.0, 2.0 * 3.141592653589793),
        nx=64,
        ny=64,
        dt=5e-3,
        t_final=10.0,
        save_dt=0.1,
        boundary="periodic",
        true_support=("u omega_x", "v omega_y", "omega_xx", "omega_yy"),
        weak_support=(6, 6, 5),
        weak_stride=(8, 8, 4),
        params={"nu": 0.01, "Re": 100.0},
    ),
}


PDE_LIST = [
    "viscous_burgers",
    "kdv",
    "allen_cahn",
    "kuramoto_sivashinsky",
    "swift_hohenberg",
    "advection_diffusion",
    "chafee_infante",
    "fisher_kpp_llm4ed",
    "biological_transport",
    "nagumo_reaction_diffusion",
    "nonlinear_schrodinger",
    "gray_scott",
    "allen_cahn_neurosym",
    "lambda_omega",
    "navier_stokes_vorticity",
]


def get_config(name: str) -> PDEConfig:
    try:
        return CONFIGS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown PDE {name!r}. Valid names: {list(CONFIGS)}") from exc


def config_to_jsonable(config: PDEConfig) -> dict[str, Any]:
    out = dict(config.__dict__)
    out["save_every"] = config.save_every
    out["n_steps"] = config.n_steps
    out["n_saved"] = config.n_saved
    return out
