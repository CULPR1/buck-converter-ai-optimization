"""Converter, controller-bound and optimisation settings.

All values follow Section IV of Nikiforos et al., "AI-Based Optimization of a
DC-DC Buck Converter Control Network Across DCM and CCM Operating Region",
ISCAS 2025 (doi:10.1109/ISCAS56072.2025.11043707).
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class BuckParams:
    L: float = 8.2e-6        # filter inductance [H]
    Co: float = 260e-6       # output capacitance [F]
    esr_L: float = 5e-3      # inductor series resistance [ohm]
    esr_C: float = 5e-3      # capacitor ESR [ohm]
    k_ff: float = 30.0       # input-voltage feed-forward constant, Vpk = Vin / k_ff
    v_ref: float = 0.8       # reference voltage [V]
    v_out: float = 5.0       # regulated output voltage [V]
    f_sw: float = 500e3      # switching frequency [Hz]
    delta_i: float = 3.0     # load-current step amplitude [A]
    eps: float = 0.004       # settling band (eps*Vout = 20 mV)

    @property
    def w_sw(self) -> float:
        return 2 * np.pi * self.f_sw

    def rl_crit(self, vin):
        """Critical load resistance, eq. (9): CCM if RL < RL_crit, DCM otherwise."""
        vin = np.asarray(vin, dtype=float)
        return 2 * self.L * self.f_sw * vin / (vin - self.v_out)


@dataclass(frozen=True)
class GridParams:
    """Operating points (RL_i, Vin_j) used in the fitness function, eq. (6)."""
    n: int = 10
    vin_range: tuple = (15.0, 60.0)    # linearly spaced
    rl_range: tuple = (0.5, 500.0)     # logarithmically spaced

    def points(self):
        vin = np.linspace(*self.vin_range, self.n)
        rl = np.logspace(np.log10(self.rl_range[0]), np.log10(self.rl_range[1]), self.n)
        RL, VIN = np.meshgrid(rl, vin, indexing="ij")
        return RL.ravel(), VIN.ravel()


# Component bounds (Section III-A). Order of the decision vector:
#   x = [R1, R2, R3, C1, C2, C3]
PARAM_NAMES = ("R1", "R2", "R3", "C1", "C2", "C3")
LOWER = np.array([5e3, 5e3, 100.0, 1e-12, 1e-12, 1e-12])
UPPER = np.array([5e6, 5e6, 1e6, 10e-9, 10e-9, 10e-9])

# Fitness weights (Section IV): f = l0*ITAE + l1*ISE + l2*IAE
LAMBDAS = (1.0, 1e-5, 1e-6)

# Conventionally designed controller from Table III (wc = wsw/10)
STANDARD = np.array([13e3, 5.5e3, 144.0, 10.5e-9, 4.41e-9, 115e-12])
# Best controllers reported in Table III (for reference / comparison)
PAPER_GA = np.array([5e3, 10e3, 966.0, 423e-12, 1e-9, 1e-12])
PAPER_PSO = np.array([5e3, 31.6e3, 521e3, 1.39e-9, 5.72e-9, 1e-12])


@dataclass
class OptimConfig:
    pop_size: int = 100
    stall_generations: int = 3      # stop when best fitness is unchanged for this many iterations
    stall_tol: float = 1e-6         # relative change regarded as "unchanged"
    max_generations: int = 200
    # GA (MATLAB `ga`-like)
    crossover_fraction: float = 0.8
    mutation_rate: float = 0.2
    mutation_scale: float = 0.1     # gaussian sigma as a fraction of the (log-)range
    tournament_size: int = 2
    elite_fraction: float = 0.05
    # PSO (MATLAB `particleswarm`-like)
    inertia_range: tuple = (0.1, 1.1)
    c_cognitive: float = 1.49
    c_social: float = 1.49
    extra: dict = field(default_factory=dict)
