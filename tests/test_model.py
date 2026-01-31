"""Sanity checks for the small-signal model and the fitness function."""
import numpy as np
from scipy import signal

from buckopt.config import BuckParams, GridParams, STANDARD, PAPER_GA, PAPER_PSO
from buckopt.fitness import Fitness
from buckopt.model import analyse, error_signal

bp = BuckParams()


def test_grid_is_half_ccm_half_dcm():
    RL, VIN = GridParams().points()
    ccm = RL < bp.rl_crit(VIN)
    assert ccm.size == 100 and 40 <= ccm.sum() <= 60


def test_dcm_duty_matches_ccm_at_boundary():
    vin = 30.0
    rl = bp.rl_crit(vin)
    M = bp.v_out / vin
    Re = rl * (1 - M) / M**2
    D = np.sqrt(2 * bp.L * bp.f_sw / Re)
    assert np.isclose(D, M)


def test_ccm_step_response_matches_scipy():
    rl, vin = 2.0, 30.0
    R1, R2, R3, C1, C2, C3 = STANDARD
    Z1 = np.poly1d([bp.L, bp.esr_L])
    Z2n = np.poly1d([rl * bp.Co * bp.esr_C, rl])
    Z2d = np.poly1d([bp.Co * (rl + bp.esr_C), 1])
    P = Z1 * Z2d + Z2n
    Nc = np.poly1d([(R1 + R3) * C2, 1]) * np.poly1d([R2 * C1, 1])
    Dc = np.poly1d([R1 * (C1 + C3), 0]) * np.poly1d([R3 * C2, 1]) * np.poly1d([R2 * C1 * C3 / (C1 + C3), 1])
    num = -bp.delta_i * (Z1 * Z2n * Dc)
    den = P * Dc + bp.k_ff * Z2n * Nc
    t = np.linspace(0, 2e-3, 2001)
    _, y = signal.step(signal.lti(num.coeffs, den.coeffs), T=t)
    a = analyse(STANDARD, np.array([rl]), np.array([vin]))
    e = error_signal(a["rho"][0, 0], a["poles"][0, 0], t)
    assert np.max(np.abs(e - y)) < 1e-9


def test_paper_controllers_are_feasible_and_beat_standard():
    F = Fitness()
    f = F(np.stack([STANDARD, PAPER_GA, PAPER_PSO]), enforce_constraints=False)
    assert np.all(np.isfinite(f))
    assert f[1] < f[0] and f[2] < f[0]
    assert np.all(np.isfinite(F(np.stack([PAPER_GA, PAPER_PSO]))))
