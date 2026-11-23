# Experiment log

One row per run. Val scores come from `timu.metric.score_detailed` on the val split (see CLAUDE.md:
not normalized to all-zeros = 1.0). Run outputs (checkpoints, OOF predictions) go in
`experiments/<run-name>/` (gitignored).

| date | run | model / change | val score | AVE car/dog/drone/human | ATE20 car/dog/drone/human | LB public / private | notes |
|---|---|---|---|---|---|---|---|
| 2026-11-23 | all_zeros | reference | 1.0146 | 0.594 / 0.497 / 1.556 / 0.263 | 4.16 / 3.83 / 3.13 / 2.01 | — | val reference |
| 2026-11-23 | integration_pure | strapdown: static alignment, gyro attitude, integrate accel, v0=0 (`scripts/baseline_integration.py`) | 4158.7 | 1483 / 118 / 100 / 2201 | — | not submitted | diverges: tilt error 3–39° → gravity leaks ~0.5–6 m/s² into accel |
| 2026-11-23 | integration_leaky_tau0.5 | same + velocity leak, tau chosen on train (grid 0.5–100 s, best = smallest) | 5.797 | 1.74 / 0.65 / 3.27 / 2.44 | — | not submitted | worse than zeros; train optimum is tau→0, i.e. predicting zero |
| 2026-11-23 | integration_oracle_att | DIAGNOSTIC: GT attitude + GT v0, pure integration | 68.15 | 2.61 / 33.3 / 4.70 / 26.7 | — | n/a | accel bias alone diverges on long trajectories |
