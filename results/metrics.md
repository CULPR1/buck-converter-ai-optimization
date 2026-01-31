| Controller | R1 | R2 | R3 | C1 | C2 | C3 | f_c (CCM) | σ CCM | σ DCM | t_s CCM | t_s DCM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Standard | 13 kΩ | 5.5 kΩ | 144 Ω | 10.5 nF | 4.41 nF | 115 pF | 57.4 kHz | 0.56% | 17.33% | 17.5 µs | 1615 µs |
| GA | 7.3 kΩ | 43.6 kΩ | 538 Ω | 176 pF | 69.2 pF | 2.99 pF | 49.9 kHz | 0.65% | 1.88% | 34.9 µs | 78 µs |
| PSO | 10.7 kΩ | 68.2 kΩ | 1 MΩ | 247 pF | 1 pF | 1.81 pF | 49.9 kHz | 0.62% | 2.39% | 18.4 µs | 98 µs |
| Paper GA | 5 kΩ | 10 kΩ | 966 Ω | 423 pF | 1 nF | 1 pF | 43.0 kHz | 0.56% | 2.48% | 19.0 µs | 130 µs |
| Paper PSO | 5 kΩ | 31.6 kΩ | 521 kΩ | 1.39 nF | 5.72 nF | 1 pF | 49.7 kHz | 0.62% | 3.07% | 15.5 µs | 138 µs |

Improvement in DCM vs Standard (mean over the evaluation grid):

- **GA**: overshoot ↓ 9.2×, settling time ↓ 20.7×  (CCM: overshoot ×1.16, settling ×2.00)
- **PSO**: overshoot ↓ 7.3×, settling time ↓ 16.4×  (CCM: overshoot ×1.12, settling ×1.05)
- **Paper GA**: overshoot ↓ 7.0×, settling time ↓ 12.4×  (CCM: overshoot ×1.01, settling ×1.09)
- **Paper PSO**: overshoot ↓ 5.6×, settling time ↓ 11.7×  (CCM: overshoot ×1.12, settling ×0.89)
