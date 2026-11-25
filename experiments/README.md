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
| 2026-11-23 | window_cnn | per-window 1-D CNN, 158K params (`scripts/train_window.py`), platform-balanced sampling, vector-norm loss, 20 epochs AdamW OneCycle 2e-3, CPU ~12 min | 0.4042 | 0.272 / 0.126 / 0.768 / 0.129 | 1.21 / 0.58 / 1.69 / 0.88 | not submitted | best = last epoch; still creeping down; train AVE 0.18 vs val 0.32 |
| 2026-11-23 | window_cnn_aux | same + platform-classification head, weight 0.1 | 0.4007 | 0.271 / 0.127 / 0.766 / 0.130 | 1.18 / 0.56 / 1.65 / 0.88 | 0.6066 / 0.4342 | +0.003 vs plain: within run-to-run noise (single seed each) |
| 2026-11-23 | ctx_gru | window encoder (init from window_cnn_aux) + 2-layer BiGRU 128 over 64-s chunks, skip to head, aux 0.1, 25 epochs, inference overlap stride 16 with Hann weights (`scripts/train_context.py`), 724K params, CPU ~25 min | 0.3114 | 0.175 / 0.116 / 0.576 / 0.126 | 0.79 / 0.56 / 1.26 / 0.79 | not submitted | context: car 0.38→0.24, drone 0.84→0.63 platform score; dog/human barely move |
| 2026-11-23 | ctx_gru_shift | same + random sub-window phase offset per chunk (labels recomputed from vel_body) | 0.2993 | 0.169 / 0.110 / 0.543 / 0.125 | 0.77 / 0.54 / 1.24 / 0.76 | 0.4792 / 0.3249 | shift aug −0.012 (single seed each) |
| 2026-11-23 | ctx_gru_shift_s1 | ctx_gru_shift with seed 1 (noise check) | 0.3005 | 0.173 / 0.111 / 0.538 / 0.125 | 0.80 / 0.54 / 1.21 / 0.79 | not submitted | seed noise ≈ ±0.002 (best epoch 0.2993 vs 0.3005; last-5 mean 0.302 vs 0.304) |
| 2026-11-23 | ctx_gru_shift_drift | ctx_gru_shift + drift loss 0.2 (mean_t \|Σ err\|/√t, t in windows) | 0.3334 | 0.193 / 0.118 / 0.627 / 0.132 | 0.84 / 0.55 / 1.41 / 0.78 | not submitted | worse everywhere incl. ATE20; t counts 1-s windows, 7th place counted 20 Hz tokens, so this is ~4.5× their weight |
| 2026-11-23 | ctx_phys | ctx_gru_shift + strap-down chunk features (gravity dir, Δv and rotation to prev/next second; `--phys`) | 0.2961 | 0.168 / 0.112 / 0.529 / 0.120 | 0.80 / 0.53 / 1.23 / 0.76 | not submitted | −0.003 vs baseline (last-5 mean 0.299 vs 0.302): at the noise edge; 80 s/epoch on CPU (features computed per batch) |
| 2026-11-23 | ctx_dense | ctx_gru_shift + dense head, 10 sub-steps per window, weight 0.5 (`--dense 0.5`) | 0.2901 | 0.164 / 0.109 / 0.514 / 0.124 | 0.75 / 0.52 / 1.18 / 0.80 | not submitted | −0.009 (last-5 mean 0.292 vs 0.302): real gain, mostly drone (0.602→0.571) |
| 2026-11-23 | gpu_ctx_phys | = ctx_phys on Kaggle GPU (reproducibility check) | 0.2953 | 0.172 / 0.112 / 0.519 / 0.121 | 0.82 / 0.53 / 1.21 / 0.77 | not submitted | matches CPU 0.2961; 32 s/epoch (features on CPU) |
| 2026-11-23 | gpu_ctx_dense | = ctx_dense on Kaggle GPU | 0.2902 | 0.165 / 0.109 / 0.513 / 0.124 | 0.76 / 0.52 / 1.18 / 0.80 | not submitted | matches CPU 0.2901; 6 s/epoch (vs ~55 on CPU) |
| 2026-11-23 | gpu_ctx_shift_e60 | ctx_gru_shift, 60 epochs instead of 25 (Kaggle GPU) | 0.2564 | 0.148 / 0.103 / 0.431 / 0.116 | 0.64 / 0.49 / 1.06 / 0.73 | 0.4199 / 0.2886 | −0.043 vs 25 epochs: biggest gain so far, mostly drone (0.602→0.488); still flat-ish improving at the end (last-5 mean 0.259) |
| 2026-11-24 | modal_dense_e100 | shift + dense 0.5, 100 epochs (Modal L4) | 0.2407 | 0.133 / 0.102 / 0.415 / 0.109 | 0.55 / 0.45 / 1.03 / 0.66 | not submitted | −0.016 vs shift e60; 3.1 s/epoch |
| 2026-11-24 | modal_dense_tu_e100 | + trajectory-uniform sampling | 0.2358 | 0.130 / 0.095 / 0.405 / 0.108 | 0.54 / 0.48 / 0.96 / 0.68 | not submitted | −0.005 vs dense e100 (last-5 mean 0.237 vs 0.242) |
| 2026-11-24 | modal_dense_phys_e100 | shift + dense 0.5 + strap-down features, 100 epochs | **0.2300** | 0.127 / 0.099 / 0.405 / 0.095 | 0.54 / 0.41 / 0.98 / 0.62 | 0.3825 / 0.2715 | −0.011 vs dense e100: physics features pay off with longer training (human 0.173→0.157, dog, car); 3.6 s/epoch |
| 2026-11-24 | modal_all_e100 | shift + dense + phys + trajectory-uniform, 100 epochs | 0.2305 | 0.120 / 0.094 / 0.408 / 0.093 | 0.51 / 0.47 / 1.01 / 0.65 | not submitted | = dense_phys_e100 (0.2300): trajectory-uniform adds nothing once phys is in |
| 2026-11-24 | modal_all_drift_e100 | same + drift loss 0.05 | 0.2319 | 0.120 / 0.095 / 0.416 / 0.097 | 0.48 / 0.46 / 1.01 / 0.65 | not submitted | no gain (car ATE20 better, rest flat/worse); drop the drift loss |
| 2026-11-24 | modal_all_e200 | shift + dense + phys + trajectory-uniform, 200 epochs | **0.2180** | 0.114 / 0.092 / 0.388 / 0.085 | 0.50 / 0.46 / 0.96 / 0.56 | 0.3777 / 0.2548 | −0.012 vs 100 epochs; best epoch 169; training length is still the main lever |
| 2026-11-24 | modal_all_e400 | modal_all_e200 recipe, 400 epochs | 0.2147 | 0.104 / 0.091 / 0.391 / 0.078 | 0.45 / 0.43 / 1.03 / 0.57 | not submitted | −0.003 vs 200 epochs (last-5 0.216 vs 0.220): diminishing returns |
| 2026-11-24 | modal_all_h256_e200 | modal_all_e200 recipe, GRU hidden 256 (2.4M params) | 0.2169 | 0.109 / 0.092 / 0.383 / 0.084 | 0.47 / 0.47 / 0.97 / 0.60 | not submitted | −0.001: wider GRU does not help |
| 2026-11-24 | modal_all_tv_e200 | modal_all_e200 recipe trained on train+val, last epoch | (0.086, val trained on) | — | — | 0.3588 / 0.2370 | **−0.018 private vs the train-only twin (0.2548)**: more data helps; private rank 38/132 |
| 2026-11-24 | q_world | modal_all_e200 recipe with world-law strap-down features (`--phys-world`, 28 feats) | 0.2155 | — | — | not submitted | −0.0025 (last-5 −0.003); 2x-speed ratio 0.63 → 0.67 |
| 2026-11-24 | q_grav | modal_all_e200 recipe + 6 gravity channels (`--grav`) | 0.2175 | — | — | not submitted | −0.0005 on val (noise); human better, drone worse; other teams saw its gain on test, not val |
| 2026-11-24 | q_reg | modal_all_e200 recipe, train L 32 / infer L 64, dropout 0.3, wd 0.1 | 0.2094 | — | — | not submitted | −0.0086: regularization pays (train AVE 0.07 vs val 0.17 = heavy overfitting) |
| 2026-11-24 | q_all | world feats + grav + L32/dropout 0.3/wd 0.1, 200 epochs | **0.2049** | — | — | not submitted | −0.013 vs 0.218 (best); fast-drone check unchanged: 2x-speed ratio 0.62 (no fix for speed saturation) |
| 2026-11-24 | w_a | q_all recipe + drone time warp p 0.5, s logU[1.0, 1.6] | 0.1964 | — | — | not submitted | −0.0085 vs q_all; fast-drone speed ratio at 2x 0.62 -> 0.90 |
| 2026-11-24 | w_b | q_all recipe + drone time warp p 0.5, s logU[0.8, 2.0] | **0.1941** | — | — | not submitted | −0.011 vs q_all (drone platform 0.411 -> 0.365); speed ratio 2x 0.93, AVE at 2x 1.53 -> 0.69 |
| 2026-11-24 | w_a_tv | w_a trained on train+val | (val trained on) | — | — | not submitted | — |
| 2026-11-24 | w_b_tv | w_b trained on train+val | (val trained on) | — | — | **0.3174 / 0.1923** | private 0.237 -> 0.192, rank 38 -> **18**/132 |
| 2026-11-24 | b_film | w_b recipe + chunk FiLM conditioning | 0.1915 | — | — | not submitted | −0.0026 (last-5 −0.0015): borderline |
| 2026-11-24 | b_tok4 | w_b recipe + 4 sub-second tokens per window into the GRU | 0.1845 | — | — | not submitted | −0.0096: real (car 0.147 → 0.132) |
| 2026-11-24 | b_film_tok4 | w_b + FiLM + 4 tokens | **0.1839** | — | — | not submitted | −0.010 (best); fast-drone ratio 2x 0.95 |
| 2026-11-24 | b_wide | w_b recipe, encoder 2x wide from scratch | 0.1947 | — | — | not submitted | no gain (loses the pretrained encoder init; 18 s/epoch) |
| 2026-11-24 | b_e400 | w_b recipe, 400 epochs | 0.1867 | — | — | not submitted | −0.0074: longer training still pays with warp |
| 2026-11-24 | c_ft_e400 | w_b recipe + FiLM + 4 tokens, 400 epochs | **0.1748** | — | — | not submitted | −0.009 vs 200 epochs; every platform better; speed ratio 2x 0.965 |
| 2026-11-24 | c_ft_e400_tv | c_ft_e400 trained on train+val | (val trained on) | — | — | **0.2847 / 0.1721** | private rank **11**/132 (10th: 0.1710) |
| 2026-11-25 | readout_c_ft | physics readout on c_ft_e400 val preds (`scripts/physics_readout.py`): per 16-s chunk body-law + world-law fits; learned gate over {network, world fit} with window + recording-level features | 0.1722 (3-fold OOF) | car .129 / dog .127 / drone .316 / human .117 (platform scores) | — | applied to c_ft_e400_tv test preds: **0.2727 / 0.1641** | −0.008 private, −0.012 public vs the same network without it; private rank **8**/132 |
