#!/usr/bin/env python3
"""Compare the optimised controllers with the conventional (Table III) design.

Produces, in results/:
  metrics.csv / metrics.md      overshoot sigma and settling time per operating point
  fig_ratio_sigma.png           sigma_std / sigma_opt vs RL   (cf. paper Fig. 4a)
  fig_ratio_settling.png        ts_std / ts_opt vs RL         (cf. paper Fig. 4b)
  fig_transients.png            load-step error waveforms, one CCM and one DCM point
  fig_bode.png                  loop gain of each controller (CCM and DCM)
  fig_convergence.png           best fitness vs iteration for every run
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from buckopt.config import BuckParams, GridParams, STANDARD, PAPER_GA, PAPER_PSO, PARAM_NAMES
from buckopt.fitness import Fitness, transient, step_metrics
from buckopt.model import compensator_polys, plant_polys, peval, pmul, W0

COLORS = {"Standard": "#6b6b6b", "GA": "#2a7fff", "PSO": "#e8590c",
          "Paper GA": "#9ec5ff", "Paper PSO": "#ffb38a"}


def load_controllers(out, include_paper):
    ctrls = {"Standard": STANDARD}
    for name in ("ga", "pso"):
        p = os.path.join(out, f"{name}_best.json")
        if os.path.exists(p):
            d = json.load(open(p))
            ctrls[name.upper()] = np.array([d["components"][k] for k in PARAM_NAMES])
    if include_paper:
        ctrls["Paper GA"], ctrls["Paper PSO"] = PAPER_GA, PAPER_PSO
    return ctrls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--paper", action="store_true", help="also evaluate the Table III GA/PSO values")
    args = ap.parse_args()
    bp = BuckParams()
    ctrls = load_controllers(args.out, args.paper)
    names = list(ctrls)
    X = np.stack([ctrls[n] for n in names])

    # ---------------- metrics on a dense evaluation grid
    vins = np.array([15.0, 37.0, 60.0])
    rls = np.logspace(np.log10(0.5), np.log10(500), 40)
    RL, VIN = np.meshgrid(rls, vins, indexing="ij")
    RL, VIN = RL.ravel(), VIN.ravel()
    tr = transient(X, RL, VIN, bp)
    sigma, ts = step_metrics(tr["t"], tr["e"], bp)
    ccm = tr["ccm"][0]

    F = Fitness()
    fit_c = F(X)
    fit_u = F(X, enforce_constraints=False)
    fc_grid = transient(X, F.RL, F.VIN, bp)["fc"]

    rows = []
    for i, n in enumerate(names):
        rows.append(dict(
            controller=n,
            fitness=fit_c[i], fitness_unconstrained=fit_u[i],
            fc_ccm_kHz=np.nanmax(fc_grid[i][tr_ccm(F, bp)]) / 1e3,
            sigma_ccm_pct=100 * sigma[i, ccm].mean(), sigma_dcm_pct=100 * sigma[i, ~ccm].mean(),
            ts_ccm_us=1e6 * ts[i, ccm].mean(), ts_dcm_us=1e6 * ts[i, ~ccm].mean(),
            **{k: v for k, v in zip(PARAM_NAMES, X[i])}))
    write_tables(rows, args.out)

    # ---------------- Fig 4a/4b style ratio plots
    for metric, vals, fname, label in (
            ("sigma", sigma, "fig_ratio_sigma.png", r"$\sigma_{std}/\sigma_{opt}$"),
            ("ts", ts, "fig_ratio_settling.png", r"$t_{s,\epsilon}^{std}/t_{s,\epsilon}^{opt}$")):
        opt_names = [n for n in names if n != "Standard"]
        fig, axes = plt.subplots(1, len(opt_names), figsize=(5.2 * len(opt_names), 4), squeeze=False)
        for ax, n in zip(axes[0], opt_names):
            i = names.index(n)
            for vin, ls in zip(vins, ("-", "--", ":")):
                m = VIN == vin
                ratio = vals[0, m] / np.maximum(vals[i, m], 1e-12)
                ax.loglog(RL[m], ratio, ls, color=COLORS.get(n, "k"), lw=2, label=f"Vin = {vin:g} V")
                ax.axvline(bp.rl_crit(vin), color="k", lw=0.8, ls=ls, alpha=0.5)
            ax.axhline(1, color="k", lw=1, ls="--")
            ax.axvspan(rls[0], bp.rl_crit(60), color="tab:red", alpha=0.06)
            ax.axvspan(bp.rl_crit(15), rls[-1], color="tab:blue", alpha=0.06)
            ax.set_xlabel(r"$R_L$ [$\Omega$]")
            ax.set_ylabel(label)
            ax.set_title(f"{n} vs Standard  (CCM left | DCM right)")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, fname), dpi=150)
        plt.close(fig)

    # ---------------- transient waveforms (points like A and B in Fig. 4c)
    pts = [(2.0, 37.0, "CCM: RL = 2 Ω, Vin = 37 V"), (200.0, 37.0, "DCM: RL = 200 Ω, Vin = 37 V")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (rl, vin, title) in zip(axes, pts):
        trp = transient(X, np.array([rl]), np.array([vin]), bp)
        tmax = 0.15e-3 if rl < bp.rl_crit(vin) else 3e-3
        t = np.linspace(0, tmax, 3000)
        from buckopt.model import analyse, error_signal
        a = analyse(X, np.array([rl]), np.array([vin]), bp)
        for i, n in enumerate(names):
            e = error_signal(a["rho"][i, 0], a["poles"][i, 0], t)
            ax.plot(t * 1e3, e * 1e3, color=COLORS.get(n, "k"), lw=1.8, label=n)
        ax.axhspan(-bp.eps * bp.v_out * 1e3, bp.eps * bp.v_out * 1e3, color="green", alpha=0.08,
                   label="±20 mV band")
        ax.set_xlabel("t [ms]")
        ax.set_ylabel("e(t) [mV]")
        ax.set_title(f"{title}, 3 A load step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_transients.png"), dpi=150)
    plt.close(fig)

    # ---------------- loop-gain Bode plots
    f = np.logspace(1, np.log10(5e6), 500)
    sj = 1j * 2 * np.pi * f / W0
    Nc, Dc = compensator_polys(X)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for col, (rl, vin, title) in enumerate(pts):
        pl = plant_polys(np.array([rl]), np.array([vin]), bp)
        T = peval(pmul(pl["num_T"], Nc), sj) / peval(pmul(pl["den_T"], Dc), sj)
        for i, n in enumerate(names):
            axes[0, col].semilogx(f, 20 * np.log10(np.abs(T[i])), color=COLORS.get(n, "k"), label=n)
            axes[1, col].semilogx(f, np.degrees(np.unwrap(np.angle(T[i]))), color=COLORS.get(n, "k"))
        axes[0, col].axhline(0, color="k", lw=0.8)
        axes[0, col].axvline(bp.f_sw / 10, color="k", ls="--", lw=0.8)
        axes[0, col].set_title(f"Loop gain T(s) — {title}")
        axes[0, col].set_ylabel("|T| [dB]")
        axes[1, col].set_ylabel("∠T [deg]")
        axes[1, col].set_xlabel("f [Hz]")
        for ax in axes[:, col]:
            ax.grid(True, which="both", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_bode.png"), dpi=150)
    plt.close(fig)

    # ---------------- convergence
    hist = sorted(glob.glob(os.path.join(args.out, "*_run*_history.csv")))
    if hist:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for h in hist:
            d = np.genfromtxt(h, delimiter=",", names=True)
            algo = os.path.basename(h).split("_")[0].upper()
            ax.semilogy(d["gen"], d["best"], color=COLORS[algo], alpha=0.8,
                        label=algo if algo not in ax.get_legend_handles_labels()[1] else None)
        ax.set_xlabel("iteration")
        ax.set_ylabel("best fitness F")
        ax.set_title("Optimisation convergence (all runs)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig_convergence.png"), dpi=150)
        plt.close(fig)
    print(open(os.path.join(args.out, "metrics.md")).read())


def tr_ccm(F, bp):
    return F.RL < bp.rl_crit(F.VIN)


def write_tables(rows, out):
    import csv
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    std = rows[0]
    lines = ["| Controller | R1 | R2 | R3 | C1 | C2 | C3 | f_c (CCM) | σ CCM | σ DCM | t_s CCM | t_s DCM |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['controller']} | {eng(r['R1'], 'Ω')} | {eng(r['R2'], 'Ω')} | {eng(r['R3'], 'Ω')} | "
            f"{eng(r['C1'], 'F')} | {eng(r['C2'], 'F')} | {eng(r['C3'], 'F')} | {r['fc_ccm_kHz']:.1f} kHz | "
            f"{r['sigma_ccm_pct']:.2f}% | {r['sigma_dcm_pct']:.2f}% | "
            f"{r['ts_ccm_us']:.1f} µs | {r['ts_dcm_us']:.0f} µs |")
    lines.append("")
    lines.append("Improvement in DCM vs Standard (mean over the evaluation grid):")
    lines.append("")
    for r in rows[1:]:
        lines.append(f"- **{r['controller']}**: overshoot ↓ {std['sigma_dcm_pct'] / r['sigma_dcm_pct']:.1f}×, "
                     f"settling time ↓ {std['ts_dcm_us'] / r['ts_dcm_us']:.1f}×  "
                     f"(CCM: overshoot ×{r['sigma_ccm_pct'] / std['sigma_ccm_pct']:.2f}, "
                     f"settling ×{r['ts_ccm_us'] / std['ts_ccm_us']:.2f})")
    open(os.path.join(out, "metrics.md"), "w").write("\n".join(lines) + "\n")


def eng(v, unit):
    for p, s in ((1e6, "M"), (1e3, "k"), (1, ""), (1e-9, "n"), (1e-12, "p")):
        if abs(v) >= p * 0.999:
            return f"{v / p:.3g} {s}{unit}"
    return f"{v:.3g} {unit}"


if __name__ == "__main__":
    main()
