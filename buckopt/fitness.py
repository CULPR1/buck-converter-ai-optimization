"""Fitness function, eqs. (6)-(8), and transient metrics, eq. (10)."""
import numpy as np

from .config import BuckParams, GridParams, LAMBDAS
from .model import analyse, error_signal, W0

T_MAX = 0.2          # longest simulated transient [s]
N_T = 1200           # time samples per transient
_U = np.concatenate([[0.0], np.geomspace(1e-7, 1.0, N_T - 1)])  # normalised time grid


def _time_grid(poles):
    """Per-row horizon: ~12 time constants of the slowest closed-loop pole."""
    slow = np.min(np.abs(poles.real), -1) * W0           # rad/s
    t_end = np.clip(12.0 / np.maximum(slow, 1e-12), 1e-4, T_MAX)
    return t_end[..., None] * _U


def transient(X, RL, VIN, bp=BuckParams(), chunk=8):
    """Analyse and simulate the load-step response for P controllers x M points.

    Returns dict with feasibility info, time grid t (P,M,K) and error e (P,M,K).
    """
    X = np.atleast_2d(X)
    res = {k: [] for k in ("t", "e", "feasible", "fc", "stable", "n_cross", "ccm")}
    for s in range(0, X.shape[0], chunk):
        a = analyse(X[s:s + chunk], RL, VIN, bp)
        t = _time_grid(a["poles"])
        e = error_signal(a["rho"], a["poles"], t)
        feasible = (a["stable"] & (a["n_cross"] == 1) & (a["fc"] <= bp.f_sw / 10)
                    & np.all(np.isfinite(e), -1))
        for k, v in (("t", t), ("e", e), ("feasible", feasible), ("fc", a["fc"]),
                     ("stable", a["stable"]), ("n_cross", a["n_cross"]), ("ccm", a["ccm"])):
            res[k].append(v)
    return {k: np.concatenate(v, 0) for k, v in res.items()}


def performance_indices(t, e):
    with np.errstate(over="ignore", invalid="ignore"):
        return _indices(t, e)


def _indices(t, e):
    ae = np.abs(e)
    itae = np.trapezoid(t * ae, t, axis=-1)
    ise = np.trapezoid(e * e, t, axis=-1)
    iae = np.trapezoid(ae, t, axis=-1)
    return itae, ise, iae


class Fitness:
    """F(x) = sqrt(sum_ij f_ij^2), f_ij = l0*ITAE + l1*ISE + l2*IAE; Inf if infeasible."""

    def __init__(self, bp=BuckParams(), grid=GridParams(), lambdas=LAMBDAS):
        self.bp, self.grid, self.lambdas = bp, grid, lambdas
        self.RL, self.VIN = grid.points()
        self.n_evals = 0

    def per_point(self, X, enforce_constraints=True):
        tr = transient(X, self.RL, self.VIN, self.bp)
        itae, ise, iae = performance_indices(tr["t"], tr["e"])
        l0, l1, l2 = self.lambdas
        f = l0 * itae + l1 * ise + l2 * iae
        ok = tr["feasible"] if enforce_constraints else tr["stable"]
        return np.where(ok, f, np.inf)

    def __call__(self, X, enforce_constraints=True):
        X = np.atleast_2d(X)
        self.n_evals += X.shape[0]
        f = self.per_point(X, enforce_constraints)
        with np.errstate(over="ignore", invalid="ignore"):
            F = np.sqrt(np.sum(f * f, -1))
        return np.where(np.isfinite(F), F, np.inf)


def step_metrics(t, e, bp=BuckParams()):
    """Relative over/under-shoot sigma and eps-settling time t_s (eq. 10)."""
    ae = np.abs(e)
    sigma = ae.max(-1) / bp.v_out
    thr = bp.eps * bp.v_out
    outside = ae > thr
    # index of last sample outside the band
    last = t.shape[-1] - 1 - np.argmax(outside[..., ::-1], -1)
    any_out = outside.any(-1)
    idx = np.clip(last + 1, 0, t.shape[-1] - 1)
    ts = np.take_along_axis(t, idx[..., None], -1)[..., 0]
    ts = np.where(any_out, ts, 0.0)
    return sigma, ts
