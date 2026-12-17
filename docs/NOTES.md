# Working notes

Newest first in each section. Sources: `docs/discussions/DIGEST.md` (thread ids in brackets).

## Local validation

- `timu.metric` = official scorer + our per-window solution table. Host-stated conventions
  (739576 §4.1): orientation at the window midpoint, `dt = ts[a+199] − ts[a]` = 0.995 s.
  **Calibrated 2026-11-23:** orientation at frame a+100, path point at frame a+199 reproduces the
  host's val floor exactly (GT velocities → macro ATE20 0.106556 m; car 0.0404, dog 0.0442,
  drone 0.1553, human 0.1863). Path point at a+0 or a+100 is far off (0.67 / 0.37), so the
  convention matters. `scripts/calibrate_solution.py` re-checks it.
- Val references (official scorer, our solution table):

  | submission | val score | AVE | ATE20 | drone AVE |
  |---|---|---|---|---|
  | ground truth | 0.0137 | 0 | 0.1066 | 0 |
  | all zeros | 1.0146 | 0.7273 | 3.2829 | 1.556 |
  | per-platform train mean (needs platform, reference only) | 1.0569 | 0.7237 | 3.6352 | 1.575 |

  7th place reported all-zeros 1.015 on val (742640) — matches.
- The `lb` column in `{train,val}_windows.csv` is empty everywhere (not documented).
- Val is blind to one drone family: a high-angular-rate drone source has 63 train / **0 val** /
  16 test trajectories (742600). Consider a train-side holdout of that family as a second check.
- Fast-flight check (2026-11-25): held out `drone_train_0027`–`0042` as eight recording pairs. On all
  16 recordings, both gyro and accelerometer matched body-frame motion better when compared with
  the labeled orientation and velocity. The gravity-only convention check called 11 of them world-frame.
  With those pairs excluded from fitting and the same four raw-IMU features and 0.5 cutoff, the switch
  selected 12/16 fast recordings with the old labels and 16/16 with motion-aware labels. On official val
  it selected 6/9 vs 8/9 motion-aware body-frame recordings, with 0 vs 1 false positive out of 71 others.
  This measures switch selection. Measuring velocity error on the fast holdout needs fresh normalization,
  encoder initialization and context training with every recording in the holdout excluded.
- Public LB is noisy: 4 fast drone flights (2 physical flights × 2 IMUs) are ~39 % of a public
  score (742600). Trust val.

## Baselines

- **Strapdown integration does not work at all** (2026-11-23, `scripts/baseline_integration.py`,
  `experiments/integration/val_report.txt`). Pure integration: val 4159 (AVE ~1000 m/s). Gyro-only
  attitude tilts 3–6° (car, dog), 21° (human, end of trajectory) and 39° (drone after 60 s); each
  degree leaks ~0.17 m/s² of gravity into the integrated acceleration. A velocity leak only helps by
  pulling towards zero: train picks the smallest tau and still scores 5.8 on val vs 1.015 for zeros.
  Even with GT attitude and GT start velocity, integration scores 68 (accelerometer bias over
  minutes-long trajectories). The mean velocity is not observable by integration; it has to be
  learned from motion patterns.
- **Per-window CNN: val 0.404** (0.401 with a platform-classification head, within noise),
  2026-11-23, `scripts/train_window.py`. 158K params, 20 epochs on CPU in ~12 min. Drone is half the
  score (drone platform score 0.84 vs car 0.38, human 0.22, dog 0.18). 7th place reported ~0.30 for
  their per-window ResNet (742640), so there is headroom even before adding context.

- **Context GRU: val 0.311, 0.299 with shifted cuts** (2026-11-23, `scripts/train_context.py`). Window
  encoder from window_cnn_aux + BiGRU over 64-s chunks. Gains are car (platform score 0.38 → 0.24) and drone
  (0.84 → 0.60); dog and human barely move. On fast drone clips the GRU smooths toward the truth but
  under-shoots peaks.
- **Round A (2026-11-23):** seed noise ≈ ±0.002 on val (ctx_gru_shift seed 0 vs 1: 0.2993 / 0.3005), so
  treat differences < ~0.005 as noise. Drift loss at weight 0.2 hurt (0.333, worse on all platforms incl.
  ATE20); our t counts 1-s windows, so it is ~4.5× 7th place's weight. Retry at ~0.05 later.
- **Round B (2026-11-23):** dense sub-step head (`--dense 0.5`) → val 0.2901 (−0.009, beyond noise; drone
  0.602 → 0.571). Strap-down features (`--phys`) → 0.2961 (−0.003, at the noise edge). Next: combine dense +
  phys, longer training (GPU run `gpu_ctx_shift_e60` queued on Kaggle), drift loss retry at ~0.05.
- **Kaggle GPU runs (2026-11-23/24):** GPU reproduces CPU results (dense 0.2902 vs 0.2901, phys 0.2953 vs
  0.2961) at 5-6 s/epoch instead of ~55. **Training 60 instead of 25 epochs: val 0.2564 (−0.043)**, the
  largest single gain so far, mostly drone (platform score 0.602 → 0.488). Undertrained models were the
  main limit; 7th place trained up to 160 epochs.
- Strap-down features are now cheap (2026-11-24): `StrapdownTrack` integrates the gyro once per trajectory and
  reads each chunk off prefix sums (exactly equal to per-chunk integration, `tests/test_integration.py`).
  Overhead 9.6 → 0.34 s/epoch for training, ~6 → 0.3 s for val prediction.
- Compute (2026-11-24): Kaggle's free GPU queue took ~3.5 h to start v1 (24 min of T4 work); v2 waited 35+ min.
  Switched to Modal (`modal_gpu/timu_modal.py`): starts in ~1 min, L4 ~4 s/epoch, 2 runs in parallel,
  ~$0.3 per 100-epoch run from the $30 monthly credit ($8.39 used in Nov before this).
- **100-epoch batch on Modal (2026-11-24):** shift + dense → 0.2407; + trajectory-uniform sampling → 0.2358;
  + strap-down features → **0.2300** (best). At 25 epochs the physics features were noise (−0.003); at 100
  they give −0.011, mostly human/dog/car. All curves still improving late. Batch cost ~$0.65 of Modal credit.
- **Combined batch (2026-11-24):** dense + phys + trajectory-uniform at 100 epochs = 0.2305 (same as without
  trajectory-uniform); + drift 0.05 = 0.2319 (no gain, drop it); **200 epochs = 0.2180** (best epoch 169).
  Training length keeps paying: 25 → 60 → 100 → 200 epochs. Batch cost ~$0.76 ($9.80 of $30 used in Nov).
- **Batch 3 (2026-11-24):** 400 epochs = 0.2147 (−0.003 vs 200: diminishing returns); GRU hidden 256 =
  0.2169 (no gain). **Training on train+val** with the e200 recipe: private 0.237 vs 0.255 for the train-only
  twin (−0.018) — data is now the lever that pays most. Batch cost ~$1.55 ($11.35 of $30 used in Nov).
- **Winning solutions studied (2026-11-24):** `docs/winners/` (13 teams). Key finding, verified on our data:
  299 of 337 drone recordings store a world-frame accelerometer (+ mirrored gyro); our strap-down features
  assume body frame. Ranked next steps in `docs/winners/README.md`.
- **Quick-fixes batch (2026-11-24, base = modal_all_e200 0.2180):** world-law features 0.2155, gravity channels
  0.2175 (val-neutral), L32 + dropout 0.3 + wd 0.1 0.2094, **all combined 0.2049** (best). Train AVE ~0.07 vs
  val ~0.17: heavy overfitting, so regularization pays. Fast-drone check (val drones replayed faster): every
  variant still predicts only ~62 % of the true speed at 2x (87 % at 1.3x) — the speed saturation is untouched
  and is the target of time-warp augmentation. Dense-head blend at inference and offset TTA: no gain.
- **Profile (2026-11-24, `scripts/profile_context.py`, Modal A10, L32 + world feats + grav + warp):** 49.8 ms/step,
  of which **batch preparation on the CPU is 35 ms (71 %)**; GPU forward+backward+optimizer only ~14 ms. Val
  predict + score 1.5 s/epoch. Without warp (on a T4): batch prep 22 ms (41 %). The GPU mostly waits for numpy.
  Hot spots in batch prep: quaternion integration (quat_mul/_cumprod_quat) for warped chunks, done twice (strap-down
  track + gravity channels), then per-chunk window assembly. L32 doubled the step count vs L64, hence 2x epoch time.
- **Speed-up (2026-11-24):** batches prepared by 3 background DataLoader workers (`--workers`), one shared gyro
  integration per (warped) chunk, no per-step GPU sync for the loss, val scored every 5 epochs plus the last 10
  (`--eval-every`). Same config on the same A10: training-only epoch 8 s -> 2.16 s (now GPU-bound, ~14 ms/step),
  with val 9.5 -> 3.5 s. A 200-epoch run: ~33 min -> ~8-9 min, ~4x cheaper.
- **Drone time warp (2026-11-24):** on top of q_all (0.2049): s logU[1.0, 1.6] -> 0.1964; **s logU[0.8, 2.0]
  -> 0.1941**. Fast-drone check: speed ratio at 2x 0.62 -> 0.93, AVE at 2x 1.53 -> 0.69 — the saturation is
  gone. Train+val twin w_b_tv: **private 0.192 (rank 18/132)**, from 0.237. The val→private gap shrank
  (train-only 0.194 val vs 0.192 private for the train+val twin), consistent with test drones being faster.
- **Physics post-processing attempts (2026-11-24, `src/timu/physics.py`, on w_b val predictions 0.1941):** none
  beats the network yet.
  - 16-s rigid body-law chunk fit: much worse (gyro bias + gravity leakage grow quadratically).
  - Window-level RTS with filtered gravity: best 0.1958. Joint velocity+gravity RTS: best 0.2016.
  - Calibrated 13-state RTS (+ accel bias, mounting rotation, scale per recording): best 0.1950, only by
    trusting the network almost fully. Works on synthetic data (all in tests/test_physics.py).
  - Why (measured with TRUE velocity + gravity): the IMU's one-second velocity-change prediction disagrees with
    the labels by car 0.08 / dog 0.17 / human 0.26 / body-drone 0.49 m/s; with an oracle per-recording
    rotation+scale+bias calibration car 0.08 / dog 0.14 / human 0.09 / drone 0.12 — about the network's own
    per-window error, so at 1 Hz the IMU adds little. Oracle headroom is real (removing high-frequency error:
    val 0.163; per-recording offset+scale per axis: 0.168). Marco fuses at 10 Hz tokens with network
    uncertainty, exact window-mean factors, ZUPT and per-platform tuning — a larger build.
- **Network improvements (2026-11-24, base w_b 0.1941):** 4 sub-second tokens per second into the GRU 0.1845
  (−0.010, real); FiLM chunk conditioning 0.1915 (borderline); both 0.1839 (best); wide encoder from scratch
  0.1947 (no gain); 400 epochs 0.1867 (−0.007). Batch ~$2.4 ($19.14 of $30 used in Nov).
- **Physics readout works (2026-11-25, `scripts/physics_readout.py`):** the earlier attempts skipped what made 6th
  place's version work. Per 16-s chunk, a body-law fit AND a world-law fit (start velocity, drift, start attitude via
  alternating LS + Procrustes; `timu.physics.world_fit`) are fitted to the network's predictions; a small learned
  gate mixes {network, world fit} per window from fit residuals, how far the fit moves the prediction, gyro noise
  level and recording-level medians — no platform labels, one rule for all recordings. Fitted on the train-only
  model's val predictions (3-fold OOF val 0.1748 -> 0.1722; drone 0.328 -> 0.316, car/human unchanged), applied
  to the train+val model's test predictions: private 0.172 -> **0.164** (rank 8), public 0.285 -> 0.273.
  The world fit is the useful part (room-axis drones); the body fit and an uncontrolled 5-parameter mix hurt human.
- **Rotor-drag step (2026-11-25; code recovered from build/ into scripts/ on 2026-12-02):** `rotor_drag_*.py`,
  `fast_flight_selector.py`, `audit_fast_frames.py`, `replay_setup.py`, `score_rotor_drag_probe.py`. They import
  6th place's published smoother `replay_frozen_body_v4b_20260912.py` from
  `external/winners/06-thisray/vendor/scripts` (thisray, licence **CC BY-NC 4.0**: fine for this non-commercial
  project, keep the attribution). Inputs/caches they read live in `build/*.npz` (gitignored; regenerable).
  **Rules note:** the submitted version applies the smoother to recordings picked by a raw-IMU on/off switch
  (train-only logistic model, fixed 0.5 cutoff) — a per-recording selection of a fixed physics operator, not a
  trained expert and no platform label, but close to the routing our rules discourage. The fully shared variant
  (drag fits as extra proposals in the one learned gate) scored worse on val (0.1660-0.1670 OOF vs 0.1626).
- **A10G optimisation (2026-12-02, `scripts/bench_context.py`):** per step fp32 21.4 ms GPU, TF32 17.0, bf16 19.6,
  fp16 20.2 (mixed precision does not help: the GRU — ~63 % of GPU time — is latency-bound, ~400 tiny sequential
  kernels per step). Losses now use masked means (no device-to-host syncs). 8 CPUs vs 4: +5 % for +15 % cost, no.
  Defaults now TF32 + cuDNN autotune + fused AdamW; standard recipe uses `--chunks 32 --lr 1.4e-3`: 600 epochs in
  23 min (was 62 on T4/no opts) at equal accuracy (val 0.1706 / 0.1698 at 16 chunks vs 0.1723).
  Transformer instead of the GRU (ALiBi, 3 layers): 1.5x faster GPU step but val 0.191 (0.184 with 32-s inference
  chunks) vs 0.170 — worse on drone and car; only ~10 % faster end-to-end once the CPU pipeline limits. Keep GRU.
  Next speed lever if needed: build batches on the GPU (the CPU pipeline delivers a batch every 12.6 ms).
- **Overhead cuts (2026-12-02):** val scored every 10 epochs (default) instead of 5; prepared data cached on the
  Modal volume (`$TIMU_CACHE=/data/cache`, key = hash of the preparing code): train prep 41 s -> 2.1 s load, val
  10 s -> 0.5 s; exploratory runs use `--no-extras` (skips TTA / dense-blend / warp check, ~2-3 min). Together
  ~20 % faster per exploratory 600-epoch run (~22 min). Two runs sharing one A10G (`--group-size 2`, `TIMU_CPU=8`):
  3.0 s/epoch each vs 1.97 alone -> 1.31x throughput, ~13 % cheaper per run but 1.5x slower each: not the default.
- **64 chunks per batch (2026-12-02):** lr 2e-3 -> val 0.1704, lr 2.8e-3 -> **0.1684** (last-5 0.1697), vs 0.1706 at
  32 chunks. Epoch 1.95 -> 1.64 s (41 ms/step). New standard: `--chunks 64 --lr 2.8e-3`, 600 epochs in ~18 min.
- **Cheaper GRUs and the 64-chunk bottleneck (2026-12-02):** 1-layer GRU val 0.1816, sub-second tokens mixed per
  second before the GRU (`--token-mix concat`, 32 instead of 128 recurrent steps) 0.1782, both 0.1874, vs 0.1684 —
  all worse and none faster (1.63-1.66 s/epoch). Reason (bench at 64 chunks): with 4 cores the 3 workers build a
  batch every 43 ms while the GPU step needs 33 ms, so the runs were CPU-bound, not GPU-bound. 8 cores / 7 workers:
  18 ms per batch -> 1.41 s/epoch, 16 min per 600 epochs (val 0.1706, same within noise), about the same cost per run
  (+4 cores is ~13 % of the hourly price). Now the Modal default (`TIMU_CPU=8`, workers = cores - 1). GPU profile
  (bf16): GRU fwd+bwd 34 % of kernel time, convs ~21 %, BatchNorm bwd 9 %, adaptive_avg_pool1d bwd 9 % (now a
  matmul, `models.adaptive_mean`); kernels add up to ~24 ms of the 34 ms step, the rest is launch gaps.
- **No host<->device syncs in the step (2026-12-03).** Ideas from sol, astra, Fable 5.2 and Gemini. Every 64-chunk batch holds a short chunk, so every step packed the GRU input
  with `enforce_sorted=False`, which permutes the batch with index tensors copied host->device and back: two
  stream syncs per step. FiLM copied `lengths` with a blocking copy: a third. Fixes: the sampler sorts chunks
  longest-first (`enforce_sorted=True`), FiLM copies non-blocking, val prediction copies once per trajectory,
  periodic evals skip the official cross-check in `score_detailed` (0.53 -> 0.27 s) and run every 25 epochs (34
  evals instead of 70). All outputs identical (checked on CPU). Bench: GPU step 34.6 -> 25.9 ms (the old packing
  path alone costs 5.4 ms), no syncs left (`torch.cuda.set_sync_debug_mode`), main-process threads 1/2/4 make no
  difference. 50-epoch run 1.05 s/epoch (was 1.41), worker wait 0.01 s/epoch; a 600-epoch run would take ~11-12
  min. The 600-epoch confirmation (val 0.1703, same) ran at 1.34 s/epoch on what was probably a slower host: the
  step now runs close to the CPU's kernel-launch speed, so host speed shows. The trainer now logs the host CPU
  model and per-epoch worker wait (`wait`, `alloc_retries` columns). With the syncs gone bf16 autocast helps:
  25.9 -> 22.8 ms (accuracy not tested yet).
- **bf16, 128 chunks, fewer epochs + EMA (2026-12-03).** 128 chunks/batch at lr 4e-3 (20 steps/epoch): val 0.1690,
  same as 64 chunks (600-epoch runs so far: 0.1684 / 0.1706 / 0.1703 / 0.1686, mean 0.1695), 0.96 s/epoch, 10.5 min
  -> new standard (lr 5.6e-3: 0.1714, worse). bf16 autocast: val 0.1686, accuracy fine, but 1.15 s/epoch in the real
  run vs 0.91 predicted by the GPU-alone benchmark; hosts vary by up to ~25 % now that the step runs near the
  CPU's kernel-launch speed, so only a same-container comparison can say whether bf16 is faster. Weight EMA
  (`--ema`, sync-free, off by default): no gain (0.1708 EMA vs 0.1703 raw at 450 epochs; OneCycle already anneals
  to ~0). 450 epochs: 0.1703, ~0.001 worse than the 600-epoch mean, within noise; 9.4 min.
- **bf16 at 128 chunks (2026-12-03).** Same-container bench: real pipeline TF32 46.4 ms/step, bf16 33.5 (-28 %);
  launch floor (2-chunk batch) 8.8 / 11.0 ms, so 128-chunk steps are GPU-bound, not launch-bound. But two 600-epoch
  bf16 runs scored 0.1729 and 0.1727 (last-5 0.1736 both) vs 0.1690 in TF32, worse mainly on drone (0.278 vs
  0.269): rejected. (bf16 at 64 chunks scored 0.1686, one run.) Speed for reference: 0.73 s/epoch on 8 cores (the
  7 workers fall behind: 39 ms per 128-chunk batch), 0.69 on 12. Untested: bf16 for the CNN only, GRU in fp32.
- **Seed noise is ~0.004 on val, not +-0.002 (2026-12-03).** fp32 at 128 chunks: 0.1690 (seed 0) vs 0.1730
  (seed 1); bf16 except the GRU: 0.1696 vs 0.1778; drone AVE alone moves 0.266-0.298. Changing only the worker
  count (data order) moved bf16 0.1729 -> 0.1727, so the seed's model init / dropout dominates. Paired by seed,
  every bf16 scope is worse than fp32 (`--amp-scope`: all +0.0038, CNN only +0.0032, all but the GRU +0.0006 /
  +0.0048), ~+0.003 on average at -18 to -28 % step time: bf16 rejected. Earlier single-run calls with gaps under
  ~0.004 (64 vs 128 chunks, lr picks, EMA, 450 epochs) are not decisive. **Compare configs on >= 2 paired seeds
  (`--seed`)**; submissions could average checkpoints of one run but not ensembles of seeds (rules).
  64 vs 128 chunks, paired: seed 0 0.1703 vs 0.1690, seed 1 0.1713 vs 0.1730 (means 0.1708 / 0.1710): equal, so
  128 chunks at lr 4e-3 stays the standard (0.96 s/epoch, 10.5 min vs 1.09 s, 11.9 min). Speed work summary:
  62 min (T4) -> 10.5 min per 600-epoch run; the step is GPU-bound in fp32 (47 ms, launch floor 9 ms).
- **Accuracy panel, round 1 (2026-12-03).** Ideas from sol, astra and Fable 5.2:
  longer physics-fit horizon, a racing-family holdout (`drone_train_0000-0042`) as a test-like check, rotor drag
  inside the network, per-chunk loss averaging, an ATE-aware fine-tune in GT-rotated coordinates, fitting the
  readout on cross-fitted predictions of all 475 recordings. Tested so far (two seeds each):
  - Readout horizon (`physics_readout.py --L`, gate OOF): 16 s -0.0039 vs the network, 32 s -0.0038, 64 s 0.0000,
    128 s +0.0013, whole recording +0.0039; the drone world-only proposal degrades 0.61 (16 s) -> 0.84 (64 s). Our
    rigid world fit (V0, constant drift, R0) cannot span long horizons. Marco's long-horizon gain comes from a
    soft estimator (velocity per step, slowly varying biases / scale / rotation, network uncertainty), a
    different and larger build. Keep 16 s.
  - `--loss-norm chunk` (every chunk weighs the same; the pooled mean down-weights short and fast-warped drone
    chunks: 25 % of train drone flights are under 32 s): val worse, paired +0.0018 / +0.0041, drone AVE up.
    It targets fast test drones that val lacks, so re-judge it on the racing-family holdout.
  - **Racing holdout (2026-12-16, `--exclude racing` = `drone_train_0027-0042`, 8 flights x 2 IMUs, 598 windows;
    encoder init `window_cnn_aux_ho` trained without them).** Standard recipe, seeds 0/1, holdout score (drone only):
    base 2.587 / 2.694, `--loss-norm chunk` 2.603 / 2.632, `--warp-max 3.0` 2.622 / 2.630: all within seed noise,
    so neither idea is confirmed; both stay off. What the holdout shows instead:
    - **Unseen mounting orientation collapses.** The racing rig's second IMU is pitched ~45 deg (accelerometer tilt
      44-48 deg). All five pitched train recordings (0029, 0031, 0033, 0035, 0041) fall in the holdout, so these
      models never saw one: on them they predict 13-18 % of the true speed (AVE 4.3-4.5 m/s), and on val's two
      pitched recordings (drone_val_0005, 0007) AVE 5.2 / 2.5 vs 0.54 / 0.47 for the standard model, which has
      seen them. Hence val +0.045 (0.214 / 0.219 vs 0.169 / 0.173) from removing 0.7 % of the training windows.
      The network has no rotation invariance; a mounting rotation not in train would break it the same way.
    - **Speed saturation on unseen fast flights.** Level-IMU flights at 5.5-7.9 m/s mean (0037-0040, 0042):
      speed ratio 0.55-0.60, also with warp up to 3x. Time-warping slower flights does not teach it. The four
      fastest test flights are all public (742600), so this matters less for the private score.
    - The holdout is dominated by the orientation failure, so it is a poor proxy for test (test pitched IMUs
      are the same rig as train's). A usable variant keeps some pitched recordings in train.
  - **Mount-rotation augmentation (2026-12-16, `--rot-p 0.3 --rot-max 45`, rot_s0 / rot_s1):** body-frame recordings
    only (car/dog/human and drone-A, by `frame_from_motion`; world-frame drone-B cannot be re-mounted). Val 0.1725 /
    0.1792 vs 0.1690 / 0.1730, paired +0.0035 / +0.0062 (car and drone worse): rejected. It does buy robustness
    (`rot_check`, body-frame val with the IMU re-mounted; standard -> rot): pitch 45 car 0.57 -> 0.14, dog
    0.37 -> 0.10, drone-A 1.42 -> 0.77; roll 45 similar; yaw 90 (outside the trained range) barely moves. Test
    rigs are the train rigs, so the insurance is not worth +0.005 on val. The standard model is very
    mount-sensitive (car 0.09 -> 0.57 m/s at a 45 deg pitch).
  - **Warp frame fix (2026-12-16, `--warp-frame motion`, wf_s0 / wf_s1):** the gravity-only `classify_frame` calls 19
    level body-frame racing IMUs world-frame, so their warped accel missed the body law by 5-25 m/s^2 at s 1.6-2
    (0.7-10 with the motion label). Val 0.1655 / 0.1766 vs 0.1690 / 0.1730: mean 0.1710 both, a wash. Val racing
    recordings did not improve (drone_val_0007 / 0008 worse at both seeds, 4 recordings only). Physically right
    but no measurable gain: the default stays `gravity` so the recipe is unchanged.
- **Per-recording physics estimator (2026-12-16, `src/timu/estimator.py`, `scripts/estimator_eval.py`; design and
  review by gpt-6.3-astra + gpt-6.2-sol).** Whole-recording
  sparse least squares on body-frame recordings (raw-IMU rule: gyro 2nd-difference noise floor > 0.003 rad/s; val:
  all car/dog/human + drone_val_0000-0008): v_k, g_k per window with exact window-mean factors, gyro transport,
  accel bias. Setting C (sigma meas 0.05, v 0.1/step, g 0.02, g0 1.0, ba 0.02; chosen on c128_lr4 val in-sample,
  324-config grid, broad optimum): val 0.1691 -> 0.1660 (seed 0), 0.1730 -> 0.1702 (seed 1, not tuned on), every
  platform better. Stacks with the drone readout gate: 0.1643 -> 0.1614 / 0.1699 -> 0.1663. The gain is
  high-frequency smoothing only; what did not work, measured:
  - Slow-error removal on ground platforms is out of reach: the network's error low-passed over 16 s is only
    .031-.036 m/s (car/dog/human), while IMU dead reckoning from the TRUE velocity, with GT gravity and a fitted
    mount rotation + accel bias, is off by .42-.56 m/s after 16 s (.68-.99 after 32 s). Car/dog 1-s residuals
    have lag-1 autocorrelation -0.4 to -0.5 (label jitter: 200 Hz labels average |dv/dt| 10-18 m/s^2).
  - Network-side calibration (rotation/scale/offset per recording, linearised and iterated) blows up on real data
    (0.21-0.66): weakly observable directions absorb model errors. Off.
  - Zero-velocity anchoring: even the oracle only 0.1691 -> 0.1675.
  - Whole-recording (60 s) world fits for world-frame drones, also with a fitted gyro bias and a changing accel
    bias (`timu.physics.world_fit_full`, `scripts/world_fit_eval.py`): mean AVE .38-.49 vs network .20. Keep 16 s.
  - Test (`scripts/apply_estimator.py` on the 0.1580 submission, 47 body-frame test recordings, the 5 rotor-drag
    recordings left alone): public 0.28358 -> 0.27822, private 0.15800 -> 0.15847. Val -0.003 on three networks
    (c128_lr4, c128_lr4_s1, d_e600; order vs the gate irrelevant: 0.1653 / 0.1654) became a public-only gain.
  - Global output gain (all windows x k), checked in passing: x1.01 gives -0.001 / -0.0004 (net), -0.001 / -0.0007
    (estC); x1.04 is worse. Not worth a tuned constant.
- **Near-repeat trajectories inside a split: recording-grouped CV on val overstates post-hoc models (2026-12-16).**
  Drone-B flights repeat within a split: val 0041/0042/0045/0046 (and 0040, 0044), 0017/0018, 0024/0025, 0026/0027
  have GT body velocities within 3-25 % of each other at a 0-2 s lag, with different IMU data. Across splits there
  are no repeats: no val world-frame recording matches a train one (best relative |dv| median 0.86, none < 0.35),
  and no test recording's network prediction matches any train/val GT (median 0.92, none < 0.35; the same detector
  finds 31 % of val recordings repeating another val recording). Inside train the repeats are mostly neighbouring
  ids, plus 0044-0053 <-> 0105-0114 and 0227-0245 <-> 0251-0266. Consequences:
  - CV for anything fitted on val must group near-repeats (`scripts/slow_residual.py --group velocity`:
    connected components of GT-velocity matches < 30 %, 31 groups for the 39 world-frame val drones).
  - The world-drone residual model (HistGradientBoosting on 8/16/32-s world-fit corrections, fit residuals,
    spread, TTA spread, motion stats; raw residual target) looked like 0.1691 -> 0.1622 / 0.1730 -> 0.1656 with
    recording folds; with velocity groups 0.167-0.170 / 0.171-0.175: no gain. Low-passed targets are worse.
  - The readout gate {net, 16-s world fit} also shrinks: seed 0 -0.004 -> -0.001/-0.0025, seed 1 -0.001/+0.006.
    It still gave -0.012 public / -0.008 private on test (c_ft_e400_tv, 2026-11-25), so val under-reads it now.
  - Fold networks for out-of-fold train predictions: `--exclude dB0..dB3` (HOLDOUTS: contiguous id blocks
    43-114 / 115-170 / 171-226 / 227-288 that no repeat pair crosses) with encoder inits
    `window_cnn_aux_dB<k>` trained without the block (val 0.464 / 0.405 / 0.422 / 0.402 vs 0.401).
  - Result (rejected): the fold networks (dB<k>_s0, standard recipe) are much worse on unseen drone-B sessions
    than the full network is on val: held-out drone AVE .70 / .52 / .78 / .49 m/s vs .27 on val; their val score
    0.264 / 0.188 / 0.186 / 0.195 (full 0.169). Each block holds flight styles the rest does not cover. The residual
    model trained on their 246 out-of-fold recordings over-corrects the full network: val 0.1691 -> 0.1794,
    0.1730 -> 0.1822; scaled x0.25 (tuned on val) -0.0014 / -0.0019, about the gate's honest gain. Dropped.
  - Side lesson: drone-B generalisation across sessions is the real drone problem: removing a quarter of the
    sessions doubles to triples the held-out drone error. More session diversity (or augmentation that mimics
    unseen flight styles) matters more than post-hoc correction.
- **Drone generalisation: where test drone error comes from (2026-12-16, CPU only; astra + sol consulted;
  scripts in `scripts/diag/`).**
  - Test world-frame drones look like val, not like unseen environments: a label-free proxy (median relative
    16-s world-fit residual, Spearman 0.73 with AVE over 285 recordings) is 0.142 on test, 0.157 on val and
    0.33-0.47 for fold networks on held-out id blocks. The block holdouts (direction error 16-24 deg vs 3 on val)
    measure unseen environments, which test does not have. Environment-invariance work (e.g. world-yaw
    augmentation) is not where test error is.
  - The worst val drones are the slow drone-A family (0.008 m/s^2 accelerometer step; train 0000-0018, val
    0000-0004, test 0017 / 0034 / 0046 / 0060 / 0081; `HOLDOUTS["slowA"]`): AVE 0.47-0.80, predicted speed ~0.5x
    (in-sample 0.99x, AVE 0.09). Not an input fingerprint (output unchanged under +-0.5 m/s^2 dither), not
    extrapolation (val speeds inside the train range), not a velocity-level offset (a per-flight constant
    world-frame offset removes 2-44 % of the squared error), but attenuated motion: predicted velocity changes
    are 0.46-0.71x the true ones at 1 s (car / human / racing 0.9-1.0).
  - It is information-limited: with gravity from the IMU alone (tilt error 1.4-1.6 deg) dead reckoning is off
    0.44-0.49 m/s after 1 s, the same size as the family's typical velocity change (0.27-0.46 m/s per s), so
    SNR ~1 and the Bayes-optimal shrinkage is ~0.5, which is what the network does. Across ~80 past runs (window
    CNN, GRU, transformer, warp on/off, rotation aug, holdouts) slow-A AVE stays 0.63-0.77, speed ratio <= 0.73.
    The physics estimator cannot fix it either (best 0.651 vs 0.657, same with GT gravity: the free accel bias
    absorbs the attenuation); a linear rotor-drag readout is worse (0.53-0.88). Stopped.
  - Side finding: IMU-trusting estimator settings (process sigma 0.03) help the racing drones a lot (val
    0005-0008: 0.48 -> 0.37) but hurt slow-A, and the global val score is unchanged (0.1659 vs 0.1660).
- **Wider dilated encoder and masked pre-training (2026-12-16; design and review consults with sol + astra).** `ENCODER_ARCHS["dilated"]` in `src/timu/models.py` (64->192 ch, dilations
  2/4, 1.24M encoder params, 25 steps, receptive field ~683 samples so mostly padding; whole model 1.93M vs 775K).
  Same recipe, 12K updates. Stop rule set beforehand: keep an arm only at >= 0.004 paired gain over two seeds.
  - Supervised window init (`train_window.py --arch dilated --aux 0.1`, 20 epochs, val 0.359 vs 0.401 for the base
    encoder) -> context val 0.1617 / 0.1582 vs 0.1690 / 0.1730: paired -0.011, bootstrap over recordings within
    platform 90 % [-0.016, -0.007], every platform better on both seeds. Kept.
  - Masked-IMU pre-training (`scripts/pretrain_ssl.py`: ~40 % hidden in 10-30-sample spans across all six axes,
    masked Huber, train IMU only, 80 epochs) helps a window model (0.332 vs 0.359), but as a context init at 0.25x
    encoder LR it gives 0.1641 / 0.1623 (-0.008), no better than from scratch (0.1635, one seed). Dropped.
  - 1200 epochs on the base model: -0.003 on both seeds (bootstrap [-0.006, -0.000]); small, stackable.
  - Physics readout on top still helps: 0.1567 / 0.1547 OOF.
  - Train+val twin `dilA_tv` + readout (gate fitted on dilA_s0 val) + rotor drag (`scripts/apply_rotor_drag.py`,
    byte-identical to the old submission on the old inputs): public 0.2836 -> **0.2503**, private 0.1580 ->
    **0.15539** (would rank 4th of 132). About a quarter of the val gain reached private, three times it reached
    public.
  - Review (sol + astra): no bug affecting the results. Fixed four robustness gaps (dilated + `--enc-width` now
    refused; window inits without config.json load as base; SSL val loss averaged over hidden samples; rotor-drag
    apply checks proposal shape and window order). Checkpoint-selection check: the dilA gain is -0.0113 at the last
    epoch and -0.0115 over the last 50 epochs vs -0.0111 at the best epoch, so no selection optimism. Untested:
    which of width / depth / dilation carries the gain (the reviewers' control: same widths, dilation 1).
    Both recommend dilA at 1200 epochs (24K updates) as the next run (~2 h, ~$2.5 train-only, more for the twin).
  - **dilA at 1200 epochs (2026-12-17, Kaggle T4 x2, fp32): no gain.** Val 0.1616 vs 0.1617 at 600 epochs (car
    and human better, drone 0.263 vs 0.259 AVE worse); with the physics readout 0.1579 vs 0.1567 (OOF), so the
    twin was not submitted. The base model's -0.003 from longer training does not carry over to the wider
    encoder. (A first attempt on Modal died when the laptop shut down; see the launcher fix.)
- Report: `scripts/make_report.py` → `reports/overview.html` (gitignored). Findings from building it: the
  "car" is a slow ground vehicle (almost always < 1.3 m/s); steady driving gives nearly flat IMU traces; the
  costliest single val recordings are car and human, because each platform's 25 % is split between few
  recordings there (7 human vs 48 drone).

## Val vs leaderboard

| model | val | public | private | would rank (private, of 132) |
|---|---|---|---|---|
| window_cnn_aux | 0.401 | 0.607 | 0.434 | 115 |
| ctx_gru_shift | 0.299 | 0.479 | 0.325 | 77 |
| gpu_ctx_shift_e60 | 0.256 | 0.420 | 0.289 | 63 |
| modal_dense_phys_e100 | 0.230 | 0.382 | 0.271 | 57 |
| modal_all_e200 | 0.218 | 0.378 | 0.255 | 49 |
| modal_all_tv_e200 (train+val) | (0.086, trained on val) | 0.359 | 0.237 | 38 |
| w_b_tv (train+val; train-only twin w_b val 0.194) | — | 0.317 | 0.192 | 18 |
| c_ft_e400_tv (train+val; twin c_ft_e400 val 0.175) | — | 0.285 | 0.172 | 11 |
| c_ft_e400_tv + physics readout | (OOF 0.1722) | 0.273 | **0.164** | **8** |
| d_e600_tv + physics readout | (OOF 0.1685) | 0.29199 | 0.16377 | 8 |
| d_e600_tv + physics readout + smoother without drag | 0.16405 | 0.29007 | 0.15868 | 7 |
| d_e600_tv + physics readout + rotor drag | (OOF 0.16256) | 0.28358 | **0.15800** | **7** |
| same + physics estimator on body-frame recordings (2026-12-16) | (d_e600 val -0.0031) | 0.27822 | 0.15847 | 7 |
| organizers' baseline | — | 0.637 | 0.456 | — |

Final private LB: #1 0.1234, #10 0.171, median 0.300. Private sat +0.026/+0.026/+0.032 above val, then
+0.041 for modal_dense_phys_e100: the val gain (−0.026) only partly reached private (−0.017). Watch this gap;
val has no trajectories of the high-angular-rate drone family that is ~1/3 of test drones (742600).
Public sits 0.15-0.21 higher (the fast public drone flights). Final leaderboards saved in data/lb/.

## Where the score is

- Drone ≈ 64–65 % of the score for the documented top solutions (742640, 742600).
- Per-window models plateau around val 0.30; trajectory context is the big lever (742640).
- Neighbour-average oracle shows drone velocity barely autocorrelates at 1 s (lag-1 0.21) vs car
  0.85 (742640): smoothing across windows helps car/dog/human far more than drone.

## What worked for others (reported val / test)

| who | model | key gains | val | test (official, all 89) | private LB |
|---|---|---|---|---|---|
| 7th place (742640) | bidirectional context over 16 s chunks, overlap-averaged, dense 20 Hz aux | context 0.30 → 0.2247; 30 → 60 epochs 0.2233 → 0.2030 | 0.203 | 0.219 | 0.161 |
| URAD (742600) | staged CNN-BiGRU over 64 windows | phase re-cut augmentation 0.258 → 0.2275; ×1.02 output scale | 0.2026 | 0.280 | — |
| V25b (740597) | TCN + rotary attention + gyro transport, 32 s | — | — | — | public 0.429 |

Common ingredients: vector Huber/L2 on the window velocity, dense-rate auxiliary target, an
integrated-displacement ("drift") loss for ATE20, small platform-classification auxiliary head,
platform-uniform then trajectory-uniform sampling, checkpoint averaging. Code + weights for 7th
place and URAD are public (links in DIGEST §5) — read them before designing our own.

## Data quirks to handle

- Drone-B: gyro z inverted relative to its own GT frame; accel not a rotation of GT specific force (742640).
- Racing-drone flights recorded by two IMUs (one pitched ~45°), IMU↔GT time offsets −10 to −70 ms,
  labels disagree by 0.15–0.9 m/s between the two IMUs (742640). Some dog trajectories have 40–150 ms offsets.
- Don't filter by GT speed with a 5 m/s gate (drops the fast half of drone) (730777).
- Shortest test trajectory: 14 windows; about half have < 65 windows (739861).

## Plan

1. ~~Data in; calibrate the solution convention; record val references.~~ Done 2026-11-23.
2. EDA per platform (speed distributions, trajectory lengths, the quirks above).
3. ~~Per-window baseline (small 1-D CNN on CPU)~~ val 0.40 → LB public 0.607 / private 0.434.
4. ~~Trajectory-context model~~ BiGRU val 0.299 (with shifted cuts) → LB public 0.479 / private 0.325.
5. Then augmentation (phase re-cuts, yaw rotation), drift loss, sampling, longer training on Kaggle GPU.
