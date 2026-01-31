# AI-Optimised Type-III Compensator for a DC-DC Buck Converter (CCM + DCM)

Python re-implementation of **Nikiforos et al., "AI-Based Optimization of a DC-DC Buck Converter Control Network Across DCM and CCM Operating Region", IEEE ISCAS 2025** ([doi:10.1109/ISCAS56072.2025.11043707](https://doi.org/10.1109/ISCAS56072.2025.11043707)).

Conventional compensator design for a voltage-mode-controlled (VMC) buck converter only considers **Continuous Conduction Mode (CCM)**. At light load the converter enters **Discontinuous Conduction Mode (DCM)**, where the plant dynamics change completely and the load-transient response degrades badly. No closed-form design covers both modes. This project uses **Genetic Algorithm (GA)** and **Particle Swarm Optimisation (PSO)** to tune the six components (R1, R2, R3, C1, C2, C3) of a Type-III compensator so that it performs well across both CCM and DCM.

## Results

On 2 CPU cores, training takes about **4–5 minutes** for 3 GA runs and 3 PSO runs with population 100. The results below compare the optimised controllers with the conventional design (paper Table III, standard design) over 120 operating points (Vin ∈ {15, 37, 60} V, RL from 0.5 Ω to 500 Ω). Each point gets a **3 A load step**, and settling is measured to a ±20 mV band.

| Controller | R1 | R2 | R3 | C1 | C2 | C3 | f_c (CCM) | σ CCM | σ DCM | t_s CCM | t_s DCM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Standard | 13 kΩ | 5.5 kΩ | 144 Ω | 10.5 nF | 4.41 nF | 115 pF | 57.4 kHz | 0.56% | 17.33% | 17.5 µs | 1615 µs |
| **GA (this repo)** | 7.3 kΩ | 43.6 kΩ | 538 Ω | 176 pF | 69.2 pF | 2.99 pF | 49.9 kHz | 0.65% | **1.88%** | 34.9 µs | **78 µs** |
| **PSO (this repo)** | 10.7 kΩ | 68.2 kΩ | 1 MΩ | 247 pF | 1 pF | 1.81 pF | 49.9 kHz | 0.62% | **2.39%** | 18.4 µs | **98 µs** |
| Paper GA (Table III) | 5 kΩ | 10 kΩ | 966 Ω | 423 pF | 1 nF | 1 pF | 43.0 kHz | 0.56% | 2.48% | 19.0 µs | 130 µs |
| Paper PSO (Table III) | 5 kΩ | 31.6 kΩ | 521 kΩ | 1.39 nF | 5.72 nF | 1 pF | 49.7 kHz | 0.62% | 3.07% | 15.5 µs | 138 µs |

The table shows mean values. σ is the relative over/undershoot, and t_s is the ε-settling time with ε = 0.004.

- **DCM:** the PSO controller cuts overshoot by **7.3×** and settling time by **16×**. GA gives 9.2× and 21×. The paper reports ≈2.5× and ≥7× from SIMPLIS simulations.
- **CCM:** the PSO controller performs the same as the standard design. The GA solution trades some CCM ringing (2× settling time) for the best DCM response. The paper notes the same "slight deterioration" in CCM.
- The paper's own Table III controllers, run through this model, show the same trend. This supports the reconstruction of the model.

| Load-step transients | Settling-time ratio (std / optimised) |
|---|---|
| ![](results/fig_transients.png) | ![](results/fig_ratio_settling.png) |

There are more plots in [`results/`](results): overshoot ratio, loop-gain Bode plots and convergence curves.

## How it works

1. **Small-signal models** (`buckopt/model.py`): averaged CCM model (L, Co, ESRs) and reduced-order DCM model (Erickson & Maksimović, parameters `Re, D, r, j` from paper Table I). Both use input-voltage feed-forward, `Vpk = Vin/kFF`.
2. **Type-III compensator**, eq. (3): an integrator plus two zeros and two poles set by R1–R3 and C1–C3.
3. **Closed-loop load-step response**, eqs. (4)–(5): `e(t) = L⁻¹{−Zout(s)/(1+T(s)) · ΔI/s}`. It is computed analytically from closed-loop poles and residues, fully vectorised over (population × operating points). The model is checked against `scipy.signal.step` in the tests.
4. **Fitness**, eqs. (6)–(8): `F = sqrt(Σ f_ij²)` over a 10×10 grid of (RL, Vin). Vin is linearly spaced from 15 V to 60 V and RL is log-spaced from 0.5 Ω to 500 Ω, so about half the points are CCM and half DCM. Each point scores `f = λ0·ITAE + λ1·ISE + λ2·IAE`. A candidate is rejected (F = ∞) if it is unstable, has more than one crossover, or has a crossover above f_sw/10.
5. **Optimisers** (`buckopt/optimizers.py`), with the paper's settings:
   - GA: population 100, tournament size 2, 5% elitism, 80% scattered crossover, 20% Gaussian mutation.
   - PSO: 100 particles, adaptive inertia from 0.1 to 1.1, cognitive and social coefficients both 1.49.
   - Both stop when the best fitness has not changed for 3 iterations. They run several seeds and keep the best result.

Converter: L = 8.2 µH, Co = 260 µF, ESR_L = ESR_C = 5 mΩ, f_sw = 500 kHz, Vout = 5 V, Vref = 0.8 V, kFF = 30.

## Quick start

```bash
git clone <this-repo> && cd buck-converter-ai-optimization
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py --quick        # 10-second smoke test
python train.py                # full run: GA + PSO, 3 seeds each (~5 min on a laptop)
python evaluate.py --paper     # metrics table + figures in results/
pytest -q                      # model sanity checks
```

Useful flags: `--algo ga|pso|both`, `--runs N`, `--pop N`, `--stall N` (stopping patience), `--max-gen N`, `--seed N`.

## Implementation notes and deviations from the paper

- The paper used MATLAB `ga`/`particleswarm` and validated in SIMPLIS. Here everything is NumPy, and validation uses the same small-signal model. There is no switching simulation.
- Components are searched in **log10 space**, because they span several decades. The paper does not say which encoding it used.
- The text of eq. (3) shows the integrator term as `R1(C2+C3)`. This repo uses the standard Type-III form `R1(C1+C3)`, which matches the zero/pole structure and gives the standard design a ~57 kHz crossover. With the other form it would be ~130 kHz.
- In this model the standard design crosses over at 57 kHz, which is slightly above the f_sw/10 limit. It is therefore evaluated without the constraint and used only as the baseline.
- The transient integrals are truncated at about 12 time constants of the slowest closed-loop pole, capped at 200 ms.

## Repository layout

```
buckopt/
  config.py       converter parameters, bounds, paper controllers, optimiser settings
  model.py        CCM/DCM small-signal models, Type-III compensator, closed-loop poles/residues
  fitness.py      ITAE/ISE/IAE fitness, constraints, overshoot & settling metrics
  optimizers.py   GA and PSO
train.py          run the optimisation ("training")
evaluate.py       compare against the standard design, generate figures
tests/            model validation against scipy
results/          outputs of the reference run
```

## Reference

L. Nikiforos, G. Gabriele, F. Gabriele, L. Prono, F. Pareschi, R. Rovatti, G. Setti, "AI-Based Optimization of a DC-DC Buck Converter Control Network Across DCM and CCM Operating Region," *2025 IEEE International Symposium on Circuits and Systems (ISCAS)*, 2025.

This is an independent re-implementation written for learning and portfolio purposes. It is not the authors' code.
