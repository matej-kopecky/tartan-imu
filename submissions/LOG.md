# Submission log

| UTC | file | message | public / private LB |
|---|---|---|---|
| 20261123T152529Z | `20261123T152529Z_test_submission.csv` | window_cnn_aux: per-window 1D CNN 158K params + platform aux head; val 0.4007 | 0.60664 / 0.43420 (would rank 111 / 115 of 132) |
| 20261123T161437Z | `20261123T161437Z_test_submission.csv` | ctx_gru_shift: window CNN encoder + BiGRU over 64-s chunks, shifted-cut augmentation; val 0.2993 | 0.47924 / 0.32490 (would rank 75 / 77 of 132) |
| 20261124T090855Z | `20261124T090855Z_test_submission.csv` | gpu_ctx_shift_e60: CNN encoder + BiGRU, shifted cuts, 60 epochs on GPU; val 0.2564 | 0.41986 / 0.28858 (would rank 50 / 63 of 132) |
| 20261124T104715Z | `20261124T104715Z_test_submission.csv` | modal_dense_phys_e100: CNN+BiGRU, shift + dense head + strap-down features, 100 epochs; val 0.2300 | 0.38249 / 0.27147 (would rank 43 / 57 of 132) |
| 20261124T122426Z | `20261124T122426Z_test_submission.csv` | modal_all_e200: CNN+BiGRU, shift + dense + strap-down + traj-uniform, 200 epochs; val 0.2180 | 0.37767 / 0.25481 (would rank 41 / 49 of 132) |
| 20261124T125311Z | `20261124T125311Z_test_submission.csv` | modal_all_tv_e200: modal_all_e200 recipe trained on train+val (val not held out), 200 epochs | 0.35882 / 0.23700 (would rank 36 / 38 of 132) |
| 20261124T155441Z | `20261124T155441Z_test_submission.csv` | w_b_tv: CNN+BiGRU, world+body strap-down, gravity ch, L32/reg, drone time warp 0.8-2.0, 200 ep, train+val | 0.31743 / 0.19234 (would rank 18 / 18 of 132) |
| 20261124T190007Z | `20261124T190007Z_test_submission.csv` | c_ft_e400_tv: w_b recipe + FiLM + 4 tokens/s, 400 epochs, train+val (train-only twin val 0.1748) | 0.28465 / 0.17213 (would rank 10 / 11 of 132) |
| 20261125T110955Z | `20261125T110955Z_readout_submission.csv` | c_ft_e400_tv + physics readout (gate over network/world-law fit, fitted on c_ft_e400 val preds; OOF val 0.1722 vs 0.1748) | 0.27272 / 0.16409 (would rank 8 / 8 of 132) |
