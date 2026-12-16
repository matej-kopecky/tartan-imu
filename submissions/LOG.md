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
| 20261125T124437Z | `20261125T124437Z_d_e600_tv_readout_submission.csv` | d_e600_tv: 600 epochs, train+val, shared world-fit physics readout (held-out val 0.16847) | 0.29199 / 0.16377 (would rank 8 private out of 132) |
| 20261125T124445Z | `20261125T124445Z_d_e600_tv_rotor_drag_submission.csv` | d_e600_tv: 600 epochs, train+val, shared world-fit readout plus fixed raw-IMU rotor-drag switch (held-out val 0.16256) | 0.28358 / 0.15800 (would rank 7 private out of 132) |
| 20261125T132517Z | `20261125T132517Z_d_e600_tv_no_drag_control_submission.csv` | d_e600_tv: 600 epochs, train+val, world-fit readout plus same five-recording smoother with drag disabled (held-out val 0.16405) | 0.29007 / 0.15868 (would rank 7 private out of 132) |
| 20261216T124640Z | `20261216T124640Z_d_e600_tv_drag_estimator_submission.csv` | d_e600_tv + readout + rotor drag (private 0.1580) + per-recording physics estimator on body-frame recordings (val -0.003 on 3 networks) | 0.27822 / 0.15847 (would rank 7 private out of 132) |
| 20261216T202301Z | `20261216T202301Z_dilA_tv_rotor_drag_submission.csv` | dilA_tv: dilated encoder 1.93M (supervised window init) 600 ep train+val + physics readout (fit on dilA_s0 val) + rotor drag; train-only twin val 0.1617/0.1582 (2 seeds, paired -0.011) | 0.25034 / 0.15539 (would rank 5 / 4 of 132) |
