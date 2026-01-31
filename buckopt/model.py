"""Averaged small-signal models of a voltage-mode-controlled (VMC) buck converter
in CCM and DCM with a Type-III compensator (paper Sections II and III).

Everything is vectorised: one call evaluates P candidate controllers at M
operating points (RL, Vin) at once, which is what makes GA/PSO with a
100-individual population fast enough to run on a laptop.

Polynomials are stored in *ascending* order (c0 + c1 s + c2 s^2 + ...) and in a
normalised Laplace variable s' = s / W0 to keep the coefficients well scaled.
"""
import numpy as np

from .config import BuckParams

W0 = 2 * np.pi * 50e3  # frequency normalisation [rad/s]


# ----------------------------------------------------------------------------
# polynomial helpers (batched, ascending order, last axis = coefficients)
# ----------------------------------------------------------------------------
def pmul(a, b):
    a, b = np.broadcast_arrays(a[..., :, None], b[..., None, :])
    na, nb = a.shape[-2], b.shape[-1]
    out = np.zeros(a.shape[:-2] + (na + nb - 1,), dtype=np.result_type(a, b))
    for i in range(na):
        out[..., i:i + nb] += a[..., i, :] * b[..., i, :]
    return out


def padd(a, b):
    n = max(a.shape[-1], b.shape[-1])
    a = np.concatenate([a, np.zeros(a.shape[:-1] + (n - a.shape[-1],))], -1)
    b = np.concatenate([b, np.zeros(b.shape[:-1] + (n - b.shape[-1],))], -1)
    return a + b


def peval(c, x):
    """Evaluate ascending-order polys c[..., k] at points x[..., m] -> [..., m]."""
    out = np.zeros(np.broadcast_shapes(c.shape[:-1] + (1,), x.shape), dtype=complex)
    for k in range(c.shape[-1] - 1, -1, -1):
        out = out * x + c[..., k:k + 1]
    return out


def pder(c):
    k = np.arange(1, c.shape[-1])
    return c[..., 1:] * k


def proots(c):
    """Roots of ascending-order polys via batched companion-matrix eigenvalues."""
    c = np.asarray(c, dtype=float)
    lead = c[..., -1:]
    mon = c[..., :-1] / lead
    n = mon.shape[-1]
    comp = np.zeros(c.shape[:-1] + (n, n))
    comp[..., 1:, :-1] = np.eye(n - 1)
    comp[..., :, -1] = -mon
    return np.linalg.eigvals(comp)


def lin(a0, a1):
    """Polynomial a0 + a1 s' with broadcasting."""
    a0, a1 = np.broadcast_arrays(np.asarray(a0, float), np.asarray(a1, float))
    return np.stack([a0, a1], -1)


# ----------------------------------------------------------------------------
# Type-III compensator, eq. (3)
# ----------------------------------------------------------------------------
def compensator_polys(X):
    """H_comp(s) = -Nc(s)/Dc(s).

    X: (P, 6) = [R1, R2, R3, C1, C2, C3]. Returns Nc (P,3), Dc (P,4) in s'.
    Zeros: 1/((R1+R3)C2), 1/(R2 C1). Poles: 0, 1/(R3 C2), 1/(R2 C1C3/(C1+C3)).
    The integrator gain is 1/(R1 (C1+C3)) (standard Type-III network).
    """
    R1, R2, R3, C1, C2, C3 = (X[:, k] for k in range(6))
    tz1 = (R1 + R3) * C2 * W0
    tz2 = R2 * C1 * W0
    tp1 = R3 * C2 * W0
    tp2 = R2 * C1 * C3 / (C1 + C3) * W0
    ti = R1 * (C1 + C3) * W0
    Nc = pmul(lin(1.0, tz1), lin(1.0, tz2))
    Dc = pmul(pmul(lin(0.0, ti), lin(1.0, tp1)), lin(1.0, tp2))
    return Nc, Dc


# ----------------------------------------------------------------------------
# Converter: returns loop gain T = G*Nc/(Pd*Dc) pieces and Zout_CL = Nz/Dcl
# ----------------------------------------------------------------------------
def plant_polys(RL, VIN, bp: BuckParams):
    """Open-loop plant polynomials for each operating point (Table I / II).

    Returns dict with arrays of shape (M, k):
      num_T  : numerator of Hvd*Hpwm (without the compensator)
      den_T  : denominator of Hvd*Hpwm
      num_Z  : numerator of the open-loop output impedance Zout
      den_Z  : denominator of Zout (equal to den_T)
      ccm    : boolean mask (M,)
    """
    RL = np.asarray(RL, float)
    VIN = np.asarray(VIN, float)
    M = RL.size
    ccm = RL < bp.rl_crit(VIN)
    Ls, Cs = bp.L * W0, bp.Co * W0

    # ---- CCM: Z1 = esrL + sL ; Z2 = RL || (esrC + 1/sC)
    n1 = lin(np.full(M, bp.esr_L), np.full(M, Ls))
    n2 = lin(RL, RL * Cs * bp.esr_C)
    d2 = lin(np.ones(M), Cs * (RL + bp.esr_C))
    P = padd(pmul(n1, d2), n2)                     # Z1+Z2 = P/d2
    # Hvd*Hpwm = h*Z2/(Z1+Z2) * kFF/Vin = kFF * n2 / P  (h = Vin)
    numT_c = bp.k_ff * n2
    denT_c = P
    numZ_c = pmul(n1, n2)                          # Zout = Z1||Z2 = n1 n2 / P

    # ---- DCM (Table I parameters, reduced-order model of Fig. 2b)
    Mr = bp.v_out / VIN
    Re = RL * (1 - Mr) / Mr**2
    D = np.sqrt(2 * bp.L * bp.f_sw / Re)
    r = Mr**2 * Re
    j = 2 * (1 - Mr) * VIN / (D * Mr * Re)
    Rp = r * RL / (r + RL)
    n2d = lin(Rp, Rp * Cs * bp.esr_C)               # Z2 = r || RL || (esrC + 1/sC)
    d2d = lin(np.ones(M), Cs * (Rp + bp.esr_C))
    g = j * bp.k_ff / VIN                           # j * Hpwm
    numT_d = pad_to(g[:, None] * n2d, 3)
    denT_d = pad_to(d2d, 3)
    numZ_d = pad_to(n2d, 3)

    sel = ccm[:, None]
    return dict(
        num_T=np.where(sel, pad_to(numT_c, 3), numT_d),
        den_T=np.where(sel, pad_to(denT_c, 3), denT_d),
        num_Z=np.where(sel, pad_to(numZ_c, 3), numZ_d),
        ccm=ccm,
    )


def pad_to(c, n):
    if c.shape[-1] >= n:
        return c
    return np.concatenate([c, np.zeros(c.shape[:-1] + (n - c.shape[-1],))], -1)


def trim(c):
    """Drop trailing (highest-order) coefficients that are exactly zero in every row."""
    nz = np.any(np.abs(c) > 0, axis=tuple(range(c.ndim - 1)))
    last = np.max(np.nonzero(nz)[0])
    return c[..., :last + 1]


# ----------------------------------------------------------------------------
# Closed loop analysis
# ----------------------------------------------------------------------------
N_POLES = 5  # CCM closed loop is 5th order, DCM is 4th (padded)


def analyse(X, RL, VIN, bp: BuckParams = BuckParams(), n_freq=400):
    """Loop-gain crossover check, closed-loop poles and residues.

    CCM and DCM points have closed loops of different order, so they are
    analysed separately and merged. Returns dict of arrays with shape (P, M[, n]).
    """
    X = np.atleast_2d(X)
    RL = np.asarray(RL, float).ravel()
    VIN = np.asarray(VIN, float).ravel()
    ccm = RL < bp.rl_crit(VIN)
    P, M = X.shape[0], RL.size
    out = dict(poles=np.full((P, M, N_POLES), -1e6 + 0j), rho=np.zeros((P, M, N_POLES), complex),
               stable=np.zeros((P, M), bool), n_cross=np.zeros((P, M), int),
               fc=np.full((P, M), np.nan), ccm=np.broadcast_to(ccm, (P, M)))
    for mask in (ccm, ~ccm):
        if not mask.any():
            continue
        r = _analyse_same_mode(X, RL[mask], VIN[mask], bp, n_freq)
        n = r["poles"].shape[-1]
        out["poles"][:, mask, :n] = r["poles"]
        out["rho"][:, mask, :n] = r["rho"]
        for key in ("stable", "n_cross", "fc"):
            out[key][:, mask] = r[key]
    return out


def _analyse_same_mode(X, RL, VIN, bp, n_freq):
    pl = plant_polys(RL, VIN, bp)
    Nc, Dc = compensator_polys(X)
    Nc, Dc = Nc[:, None, :], Dc[:, None, :]
    nT, dT, nZ = pl["num_T"][None], pl["den_T"][None], pl["num_Z"][None]

    # Loop gain T(s) = nT*Nc / (dT*Dc)
    LN = pmul(nT, Nc)
    LD = pmul(dT, Dc)
    # Zout_CL = Zout/(1+T) = nZ*Dc / (dT*Dc + nT*Nc)
    clN = trim(pmul(nZ, Dc))
    clD = trim(padd(LD, LN))

    # --- crossover frequency check on a log grid
    f = np.logspace(0, np.log10(20 * bp.f_sw), n_freq)
    sj = 1j * 2 * np.pi * f / W0
    magT = np.abs(peval(LN, sj)) / np.abs(peval(LD, sj))
    lg = np.log(magT)
    sgn = np.sign(lg)
    cross = (sgn[..., 1:] != sgn[..., :-1])
    n_cross = cross.sum(-1)
    k = np.argmax(cross, -1)
    l0 = np.take_along_axis(lg, k[..., None], -1)[..., 0]
    l1 = np.take_along_axis(lg, (k + 1)[..., None], -1)[..., 0]
    lf = np.log(f)
    frac = l0 / (l0 - l1 + 1e-300)
    fc = np.exp(lf[k] + frac * (lf[k + 1] - lf[k]))
    fc = np.where(n_cross > 0, fc, np.nan)

    # --- closed-loop poles & step-response residues
    poles = proots(clD)                                  # (P, M, n)
    dD = pder(clD)
    rho = -bp.delta_i * peval(clN, poles) / (poles * peval(dD, poles))
    stable = np.all(poles.real < 0, -1) & np.all(np.isfinite(rho), -1)
    return dict(poles=poles, rho=rho, stable=stable, n_cross=n_cross, fc=fc)


def error_signal(rho, poles, t):
    """e(t) = L^-1{-Zout_CL(s) * dI/s}, eq. (5), evaluated at real times t [s].

    rho, poles: (..., n) ; t: (..., K) -> (..., K)
    """
    tn = t * W0
    with np.errstate(over="ignore", invalid="ignore"):
        return np.real(np.sum(rho[..., None, :] * np.exp(poles[..., None, :] * tn[..., :, None]), -1))
