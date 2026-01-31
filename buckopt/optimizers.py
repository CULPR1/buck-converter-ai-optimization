"""Genetic Algorithm and Particle Swarm Optimisation (paper Section III / IV).

Both optimisers search in log10 space of the component values, so a resistor
range of 5 kOhm..5 MOhm and a capacitor range of 1 pF..10 nF are explored
uniformly per decade. Candidates are decoded with 10**z before evaluation.
"""
import time
import numpy as np

from .config import LOWER, UPPER, OptimConfig

LB, UB = np.log10(LOWER), np.log10(UPPER)
SPAN = UB - LB


def decode(Z):
    return 10.0 ** np.clip(Z, LB, UB)


class _History:
    def __init__(self, name, verbose):
        self.name, self.verbose = name, verbose
        self.rows = []
        self.t0 = time.time()

    def log(self, gen, best, scores):
        fin = scores[np.isfinite(scores)]
        row = dict(gen=gen, best=float(best), mean=float(fin.mean()) if fin.size else np.inf,
                   feasible=int(fin.size), elapsed=time.time() - self.t0)
        self.rows.append(row)
        if self.verbose:
            print(f"[{self.name}] gen {gen:3d}  best F = {best:.4e}  "
                  f"feasible {fin.size:3d}/{scores.size}  ({row['elapsed']:.1f}s)", flush=True)


def _stalled(hist, cfg):
    if len(hist) <= cfg.stall_generations:
        return False
    ref = hist[-1 - cfg.stall_generations]
    return all(abs(h - ref) <= cfg.stall_tol * abs(ref) for h in hist[-cfg.stall_generations:])


def genetic_algorithm(fitness, cfg=OptimConfig(), seed=0, verbose=True):
    """MATLAB-`ga`-style GA: tournament(2) selection, 5% elitism,
    80% scattered-crossover children, 20% Gaussian-mutation children."""
    rng = np.random.default_rng(seed)
    n, d = cfg.pop_size, LB.size
    pop = rng.uniform(LB, UB, (n, d))
    scores = fitness(decode(pop))
    log = _History("GA", verbose)
    best_hist = []
    n_elite = max(1, int(np.ceil(cfg.elite_fraction * n)))
    n_xo = int(round(cfg.crossover_fraction * (n - n_elite)))
    n_mut = n - n_elite - n_xo

    def tournament(k):
        idx = rng.integers(0, n, (k, cfg.tournament_size))
        return idx[np.arange(k), np.argmin(scores[idx], 1)]

    for gen in range(cfg.max_generations):
        order = np.argsort(scores)
        best_hist.append(scores[order[0]])
        log.log(gen, scores[order[0]], scores)
        if _stalled(best_hist, cfg) and np.isfinite(best_hist[-1]):
            break
        elite = pop[order[:n_elite]]
        # scattered crossover: each gene from parent A or B with prob 0.5
        pa, pb = pop[tournament(n_xo)], pop[tournament(n_xo)]
        mask = rng.random((n_xo, d)) < 0.5
        kids_xo = np.where(mask, pa, pb)
        # gaussian mutation, scale shrinking linearly with generations
        shrink = 1.0 - gen / cfg.max_generations
        pm = pop[tournament(n_mut)]
        genes = rng.random((n_mut, d)) < max(cfg.mutation_rate, 1.0 / d)
        noise = rng.normal(0, cfg.mutation_scale * shrink, (n_mut, d)) * SPAN
        kids_mut = np.clip(pm + genes * noise, LB, UB)
        children = np.vstack([kids_xo, kids_mut])
        pop = np.vstack([elite, children])
        scores = np.concatenate([scores[order[:n_elite]], fitness(decode(children))])
    else:
        log.log(gen + 1, scores.min(), scores)

    i = np.argmin(scores)
    return dict(x=decode(pop[i]), F=float(scores[i]), history=log.rows, algorithm="GA", seed=seed)


def particle_swarm(fitness, cfg=OptimConfig(), seed=0, verbose=True):
    """MATLAB-`particleswarm`-style PSO with adaptive inertia in [0.1, 1.1]
    and cognitive = social = 1.49."""
    rng = np.random.default_rng(seed)
    n, d = cfg.pop_size, LB.size
    wmin, wmax = cfg.inertia_range
    x = rng.uniform(LB, UB, (n, d))
    v = rng.uniform(-SPAN, SPAN, (n, d))
    f = fitness(decode(x))
    pbest, pbest_f = x.copy(), f.copy()
    g = np.argmin(pbest_f)
    gbest, gbest_f = pbest[g].copy(), pbest_f[g]
    w, stall_c = wmax, 0
    log = _History("PSO", verbose)
    best_hist = []

    for it in range(cfg.max_generations):
        best_hist.append(gbest_f)
        log.log(it, gbest_f, f)
        if _stalled(best_hist, cfg) and np.isfinite(gbest_f):
            break
        u1, u2 = rng.random((n, d)), rng.random((n, d))
        v = w * v + cfg.c_cognitive * u1 * (pbest - x) + cfg.c_social * u2 * (gbest - x)
        x = x + v
        hit = (x < LB) | (x > UB)
        x = np.clip(x, LB, UB)
        v[hit] = 0.0
        f = fitness(decode(x))
        better = f < pbest_f
        pbest[better], pbest_f[better] = x[better], f[better]
        g = np.argmin(pbest_f)
        if pbest_f[g] < gbest_f:
            gbest, gbest_f = pbest[g].copy(), pbest_f[g]
            stall_c = max(0, stall_c - 1)
        else:
            stall_c += 1
        if stall_c < 2:
            w = 2.0 * w
        elif stall_c > 5:
            w = w / 2.0
        w = float(np.clip(w, wmin, wmax))
    else:
        log.log(it + 1, gbest_f, f)

    return dict(x=decode(gbest), F=float(gbest_f), history=log.rows, algorithm="PSO", seed=seed)
