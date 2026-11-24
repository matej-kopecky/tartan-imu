# 3. MobilityAI — private 0.15088

Kaggle: private 0.15088 (rank 3), public 0.23537 (rank 4 on public), 91 submissions, single member `suyongan`
(`data/lb/private.csv`, `data/lb/*publicleaderboard*.csv`). The README's public score 0.23537 matches the
leaderboard, so this is the team's selected submission. Not in the organizers' official top 10 of 2026-09-27
(`docs/winners/README.md`). File paths below are relative to `external/winners/03-mobilityai/`.

**One-line summary.** One 8.12 M-parameter network: a full-200-Hz dilated TCN window encoder that also sees ±1 s
of neighbouring IMU, learned-attitude input channels (gravity-relative signals plus the integrated velocity
change), a 2-layer BiGRU over 60-s chunks, FiLM conditioning, and a soft context router that mixes 4 expert
output layers. It is trained with physically exact time-scaling, drone amplitude scaling and time-reversal
augmentations, plus metric-shaped losses, for 75 k steps with EMA. Then label-free physics post-processing: a
Kalman/RTS smoother on fast drones, joint smoothing of same-flight two-IMU pairs, and a 1.02 output scale.

- **Sources read (all text files, in full):** `README.md`, `config.json` (the saved args of the final run),
  `train.py` (1,060 lines), `tartan_model.py` (1,746), `tartan_data.py` (983), `tartan_loss.py`, `ate_loss.py`,
  `tartan_predict.py`, `submit.py`, `kf_apply.py`, `kf_core.py`, `kf_meanobs.py`, `att200.py`, `batch_smooth.py`,
  `bslot_offset.py`, `acc_bias_fit.py`, `imucal.py`, `kf_fuse.py`, `calibrate.py`, `multinet.py`, `valscore.py`,
  `kaggle_metric_tartanimu_score.py` (byte-identical to our `src/timu/official_metric.py`, md5 8ed43882…).
  `full_dv_unc_trev_s42_step75000.pt` is an LFS pointer (162,696,771 bytes). That size fits EMA weights + raw
  weights + two Adam moments + the EMA shadow of 8.12 M fp32 parameters (inferred). `submission.csv`: 30,644
  rows, md5 `bff815a8…`, matches the README.
- **External links:** HF model repo https://huggingface.co/hoppery/tartanimu-iros2026-mobilityai (git remote,
  single commit 372bbde). No GitHub repo, technical report or PDF in the repo or linked from it.
- **Caveats found in the code:**
  - **The released `train.py` is not exactly the training code.** `config.json` has 6 keys that the `train.py`
    parser lacks: `exclude_ids`, `trev_plats`, `oversample_ids`, `oversample_k`, `noaug_ids`, `lp_warp`. Also,
    `train.py:498` builds `RawStore` without `trev_plats`. As released, it would add reversed twins for drones
    too and would not exclude the 3 bad recordings (inferred).
  - **The dense sub-window loss is not active in the final model.** `fix_dense: false` makes `train.py:439` pass
    `dense_sub=1` to the sampler. The dense target is then `None` (`tartan_data.py:916`) and the `w_dense`
    term at `train.py:845` is skipped. The 10-sub-window head is trained only through its mean. `train.py`'s
    `--fix_dense` help text describes this bug.
  - **Test-set feedback.** Code comments cite per-sequence scores on test from the organizers' scoring service:
    "official per-sequence scores" (`tartan_data.py:201`), "free per-sequence scoring" (`tartan_model.py:1290`),
    and "the zero-submission scorer" (`submit.py:269-271`), which was used to pick the pair-smoother gate 0.4.
    The README says the constants were fixed on held-out train/val recordings. Our rules forbid this kind of
    feedback, so any constant we take over must be re-tuned on val.
  - **Cross-trajectory pairing.** The pair averaging and pair smoother combine predictions of two different
    test recordings. That conflicts with host ruling 739861 ("as long as every window comes from the same test
    trajectory") and with our rules (inferred).

## Input & preprocessing

- **Resolution:** 200 Hz, all 200 frames of a window. The comment notes that the baseline used every 5th frame
  (`tartan_model.py:16-19`).
- **Scaling:** fixed accel/9.81 and gyro/2.0 (rad/s), with no dataset statistics (`tartan_data.py:27-28,
  483-485`). Gravity stays in the raw channels.
- **Neighbouring raw IMU:** `win_pad 200`. Each window's encoder sees 600 frames (the window ±1 s), gathered
  from the same chunk and clamped at the chunk edges and the last valid frame. Pooling then covers only the
  central 200 frames (`tartan_model.py:1444-1477` `_prep`, `:178-180` crop).
- **Input channels: 17 = 6 raw + 8 + 3.**
  - AttNet (see Architecture) gives each window an up vector, a gyro bias and a confidence.
  - `attfeat_channels` carries the up vector from the window centre to every frame by exact Rodrigues
    integration of the bias-corrected gyro. It outputs the gravity-removed parallel accel `a_par − 1`,
    `a_perp` (3), `w_par` and `w_perp` (3).
  - With `dv_feat`, 3 more channels give the gravity-free accel rotated into the window-centre frame and
    cumulatively summed, zeroed at the centre: the velocity change since the window centre, in m/s
    (`tartan_model.py:451-484`).
  - The derived channels are multiplied by sigmoid(confidence), detached. In training they are dropped per
    window with p = 0.2 (`att_drop`) so the raw path stays sufficient (`tartan_model.py:1528-1536`).
- **Attitude prior for AttNet:** `chunk_attitude`, a complementary filter over 20-frame blocks along the whole
  chunk. The gyro propagates (Rodrigues) and the block-mean accel pulls with gain 0.1 s / τ 2 s = 0.05. It runs
  forward and backward and averages the two, so there is no lag (`tartan_model.py:487-562`).
- **Spectral view:** log1p|rFFT| of the 200 samples per channel (101 bins, 0–100 Hz), then a 3-layer strided
  conv (`tartan_model.py:249-271`).
- **24 hand-built window statistics:** accel/gyro mean and std, norm mean/std/max, mean |first difference|
  (`tartan_model.py:228-246`). They feed the FiLM conditioner and the router.
- **GroupNorm everywhere.** BatchNorm collapsed at eval (measured AVE 0.23 → 0.51, `tartan_model.py:38-50`).

## Architecture (`VelNet`, 8.12 M parameters per the README)

Config: d = 384, width = 160, `encoder tcn`, `layers 4`, dropout 0.15 (`config.json`).

1. **Window encoder (TCN, no striding).**
   - Stem: Conv1d(17→160, k5) + GN + GELU.
   - 7 residual blocks with dilations 1, 2, 4, …, 64. Each has two k3 convs at 320 channels, GN and GELU.
   - Crop to the central 200 frames, mean+max pool (640), Linear → 384 (`tartan_model.py:92-193`, 7 blocks
     from the default `tcn_layers` at `:107`).
   - Receptive field about 513 samples. About 4.4 M parameters, roughly half of the model (both inferred from
     the layer shapes).
   - Comment: "The single largest architectural win was replacing the ResNet window encoder with a dilated
     TCN" (`tartan_model.py:1198`). No number is given.
2. **Spectral branch → 384,** fused with the encoder output by Linear(768→384) (`tartan_model.py:1156-1157,
   1543-1544`).
3. **Stats embedding** z = MLP(24→384→384) (`tartan_model.py:1194`).
4. **Sequence model.** Sinusoidal position encoding, then a 2-layer bidirectional GRU (192 per direction,
   dropout 0.15), then LayerNorm. It runs over the whole 60-window chunk (`context group`,
   `context_span 60 = ctx 60`) (`tartan_model.py:1212-1223, 1592, 1630-1638`). The comment "The GRU result said
   the useful bias here is recurrence, not attention" (`:674`) suggests a transformer lost.
5. **Auxiliary gravity head** on the GRU state, giving a unit up vector `g_hat` (`tartan_model.py:1191,
   1646-1649`).
6. **FiLM:** γ, β = MLP([h, z, g_hat]); h ← h·(1+γ) + β (`tartan_model.py:1229-1230, 1651-1653`).
7. **Platform handling: soft context router (one weight set).**
   - `ContextRouter` pools z over the chunk (mean+max) and gives a softmax over 4 experts at temperature 1.0.
   - The experts are route-blended weights of the final Linear layers of the direction and speed heads
     (`ExpertLinear`). No platform label is used at inference.
   - Trained with a platform cross-entropy, weight 0.1 (`tartan_model.py:727-777, 1238-1241, 1683`;
     `train.py:866-873`).
   - Each expert's speed bias starts at softplus⁻¹ of its platform's mean speed:
     `SPEED_BIAS = [-0.0903, -0.8971, 1.7073, -1.0657]` for car, dog, drone, human (`tartan_model.py:724,
     1279-1281`).
   - Comment: a logistic regression on the 24 stats identifies the platform from 1 s with 94.4 % accuracy and
     from 60 windows with 100 % (`:730-735`).
8. **Split output head.** Direction stem (LN→Linear→GELU→Dropout) → 10×3 values, each normalised to a unit
   vector. Speed stem → 10 values → softplus. 10 sub-window velocities = speed·direction, and the window output
   is their mean (`tartan_model.py:1260-1266, 1684-1691`). The comment says direction carries 68–76 % of the
   squared error on every platform (`:1262`).
9. **Uncertainty head:** log-variance from the FiLMed state (`tartan_model.py:1188, 1738`).
10. **AttNet** (about 0.1 M parameters, inferred).
    - Per-window conv stem (6→32→64→64, stride 2 each), mean-pooled, concatenated with the raw window mean and
      the filter's up vector.
    - Linear, then a BiGRU(64) over the chunk's windows, then a 7-output head: a residual on the filter's up
      (3), a gyro bias 0.05·tanh (3) and a confidence logit (1).
    - The head is zero-initialised, so it starts equal to the filter (`tartan_model.py:347-382`).
    - Warm-started from a standalone pretraining checkpoint `attnet_pre.pt` (`att_init`; `train.py:655-661`).
      How that checkpoint was trained is not stated.

**Temporal context:** 60-s bidirectional chunks (GRU and AttNet), plus ±1 s of raw IMU per window.

## Targets & losses

- **Target:** the mean body-frame velocity over the 200 frames of the randomly offset, augmented window,
  recomputed from the 200 Hz `vel_body` (`tartan_data.py:909`). Dense targets exist in code but are inactive
  (see caveats).
- **Loss terms** (`train.py:797-873`, `tartan_loss.py`):
  - **AVE:** mean Euclidean error, averaged within each chunk first and then over chunks (`loss_per_chunk`), so
    every trajectory counts once, as in the macro metric (`tartan_loss.py:16-38`). Comment: 30.8 % of drone
    trajectories are shorter than 60 windows, and the worst ten val drones average 38.5 windows.
  - **Displacement (ATE20 proxy):** weight 0.1574 = (0.4/3.116)/(0.6/0.7356).
    - Integrate predicted and GT velocity in the world frame with the GT (centre-frame) rotation per chunk.
    - Cut the chunk into 20-m pieces of GT path and subtract each piece's mean (the translation part of
      Umeyama). No rotation alignment (`align_rot` false).
    - Take the RMS per piece and the mean over pieces. It overestimates ATE20 by 1.14× on val
      (`tartan_loss.py:13, 41-102`).
  - **Direction:** speed-weighted 1−cos, weight 0.3 (`tartan_loss.py:162-175`).
  - **Heteroscedastic Laplace NLL:** ‖e‖·exp(−lv) + lv with lv clamped to ±3, weight 0.3
    (`tartan_loss.py:192-205`). exp(lv) is then an error scale in m/s (`submit.py:103`).
  - **Gravity auxiliary:** 1−cos(g_hat, GT up), weight 0.5 (`tartan_loss.py:178-189`).
  - **AttNet:** 1−cos(up, GT up), weight 0.5, plus a BCE on the confidence (target 1 when the up error is under
    8°), weight 0.1 (`tartan_loss.py:242-254`; `train.py:811-814`).
  - **Router platform cross-entropy,** weight 0.1.
- **Built but off** (weight 0): an exact differentiable ATE20 with detached Umeyama (`ate_loss.py`, `w_ate`), a
  multi-horizon displacement term (`w_hor`), CVaR on the worst drone chunks, and a world-frame error-change
  term.

## Training

- **Data:**
  - train+val, "475 released train+val recordings" (README).
  - 3 drone recordings excluded for inverted post-landing attitude labels: `drone_train_0183`,
    `drone_val_0028`, `drone_train_0140` (`config.json`).
  - No held-out set. One run, seed 42.
- **Sampling** (`tartan_data.py:732-755`):
  - For each chunk, the platform is drawn uniformly, then a trajectory uniformly within it.
  - A chunk is up to 60 windows starting at a random frame offset, so the sub-window phase is random (as in
    ours).
  - `chunk_slack 1` gives up one window on trajectories of 60 windows or fewer, so that they too get a random
    offset (`:744-753`).
  - Short chunks are padded with the last frame and mask = false.
- **Augmentations,** per chunk:
  - **Physically exact time-scaling** (`time_scale 0.3`, `consistent_warp`): speed factor s ~ U[1/1.3, 1.3].
    - Output sample k is source frame ⌊k·s⌋, with no interpolation.
    - Gravity is separated with the GT quaternion. Then v→s·v, ω→s·ω, a_lin→s²·a_lin; in code
      `f' = (f + g_b)·s²·k − g_b` (`tartan_data.py:761-771, 790-800, 845-868, 873-874`).
    - `fix_tail` shortens the chunk instead of freezing frames.
    - The comment notes that the old non-consistent warp was wrong by a factor s² (`:790-797`).
  - **Drone translational-amplitude scaling:** with p = 0.5 on drone chunks, k ~ logU[1.4, 2.4]. Then
    a_lin→k·a_lin and v→k·v, with ω and gravity unchanged (`tartan_data.py:851-867`). The motivation is that
    test drones carry about 2× the dynamic acceleration at about 1.15× the rotation rate. This was measured on
    the test IMU (`:853-855`).
  - **Time-reversed twins:** half of the car/dog/human trajectories (fixed by the seed) get a reversed copy,
    added as extra trajectories. The IMU is time-flipped, the gyro is negated around its recording mean (so the
    bias is kept) and v → −v (`tartan_data.py:519-533`; `trev_plats car,dog,human`). Drones are excluded:
    "powered flight is not time-reversible" (README). Comment: the model without it was not reversal-invariant
    (fast-drone AVE 0.2 forward → 5 reversed, `:523-525`).
  - **Random body rotation:** axis uniform on the sphere, angle U(0, 15°). Applied to accel, gyro, target and R
    (`tartan_data.py:342-361, 376-395`).
  - **Bias and noise:** per-chunk constant bias U(±0.1 m/s²) on accel and U(±0.002 rad/s) on gyro; white noise
    σ 0.02 m/s² and 0.002 rad/s (`tartan_data.py:458-482`).
  - **Built but off in the final config:** yaw rotation, reflection, sensor error matrix, bandwidth filter,
    accel/gyro delay, 40–99 Hz vibration injection, 5–20 Hz injection, low-frequency speed modulation,
    interpolated resampling, noise-level jitter.
- **Optimiser:**
  - AdamW, lr 3e-4, β = (0.9, 0.95), weight decay 0.05. 1-D parameters and expert biases are not decayed.
  - Linear warmup over 1,000 steps, then cosine decay to 2 % of the lr. Gradient clipping at 1.0.
  - bf16 autocast. Batch 32 chunks × 60 windows. 75,000 steps (`train.py:644-676, 790-1000`).
  - That is about 2.4 M chunks, about 9× our 256 K (200 × 80 × 16) (inferred).
- **EMA 0.999.** The checkpoint's `model` entry is the EMA weights (`train.py:409-430, 1034-1045`). The
  submitted checkpoint is the last step, 75,000, not one selected on a score.
- **Compute and time:** not stated. Hints: `device cuda:1`, comments about a 24 GB RTX 3090 machine, and
  "eval batch 64 needs ~25 GB" (`train.py:404`).

## Inference (the README command; `submit.py`)

1. **Overlapping chunks.**
   - ctx 60, `--stride 15`, so up to 4 placements per window. They are combined with a trapezoid taper,
     weight min(i+1, n−i, 7) (`tartan_predict.py:16-18, 42-111`).
   - Comment: stride ctx/4 measured −0.6 % against ctx/2 (`submit.py:119-121`).
   - Short trajectories (60 windows or fewer) are padded to 60 exactly as in training: the last frame repeated,
     mask false. Measured −0.5 to −1 % on 4 of 5 checkpoints (`tartan_predict.py:72-78`).
   - Only chunks of equal length are batched together, because padding leaks through the bidirectional GRU.
     Before this fix, predictions differed by 0.51 m/s between batch 2 and batch 48 (`:91-99`).
   - Inference runs in fp32.
2. **Uncertainty per window:** σ_k = exp(clamp(logvar, −3, 3)), averaged with the same taper
   (`tartan_predict.py:115-159`).
3. **Kalman/RTS fusion on fast drones** (`--kf --regime_speed 2.9 --kf_unc rel --unc_map exp`;
   `submit.py:173-223`, `kf_apply.py:28-91`, `kf_meanobs.py:72-123`, `att200.py:172-191`).
   - **Selection:** a recording is fused if the router's majority vote over its 60-window chunks says drone and
     its mean predicted speed exceeds 2.9 m/s.
   - **Attitude:** a 200 Hz Mahony filter (kp 0.2, ki 0.02, accel-trust gates on ||a|−g| and |ω|), started
     from `chunk_attitude`. It runs with both gyro signs and keeps the sign that agrees with the
     accelerometer-anchored chunk filter.
   - **Process model:** v_{k+1} = Rn_kᵀ (v_k + dv_k) between window centres, from the 200 Hz IMU, with σ 1.6 m/s.
   - **Observation model:** the network output is the window *mean*, z_k = H_k v_c,k + c_k
     (`kf_meanobs.py:72-89`). Measurement σ_k = 1.6·σ_k/mean(σ).
   - Forward KF, then RTS smoothing.
   - **Fallback gate:** keep the network output if mean|F−P| / mean|P| > 0.6.
   - With `--no_offset`, the branch that handles a quasi-static-looking accelerometer (`kf_apply.py:39`) is
     skipped entirely, so only the 0.6 gate applies (inferred from the code; the README describes a fallback).
4. **Same-flight two-IMU pairs** (`--pair_avg --pair_bs`; `submit.py:224-306`, `batch_smooth.py:17-75`).
   - **Detection:** any two recordings with equal frame count (±2) and gyro-norm correlation above 0.75.
   - **Alignment:** a mounting rotation C fitted by Kabsch on 2 Hz Butterworth low-passed gyro.
   - **Joint batch smoother** (scipy `least_squares`) on the raw network outputs of both sensors.
     - Unknowns per sensor: gyro and accel bias, v0, initial tilt, and per-second attitude-correction nodes.
     - Integration at 50 Hz.
     - Residuals: the network window means with σ from the uncertainty head; a shared body-frame velocity
       across the two sensors (σ 0.3); priors on the biases.
   - The result is averaged across the two sensors (via C). If it moves more than 0.4 (relative) from the
     simple pair average, the pair average is used instead. A comment implies 3 pairs on test.
5. **Global output scale α = 1.02** on every prediction (`submit.py:122-124, 307-309`). The help text argues
   that AVE training shrinks predictions under uncertainty and ATE20 integrates them, so the optimum is
   slightly above 1.
- **Not used:** model ensembles and checkpoint averaging other than EMA. Reversal TTA is implemented
  (`submit.py:104-172`) but not in the command.

## Data quirks handled

- **Drone gyro handedness.**
  - `gyro_canon_sign` documents that cos(df/dt, −ω×f) is negative on every drone trajectory. Choosing the sign
    from the IMU is right on 99.2 % of drone contexts (`tartan_model.py:196-225`).
  - Not used in the final model (`gyro_canon` false): the network handles it implicitly.
  - The KF tries both gyro signs (`kf_apply.py:49-58`); "all fused test recordings select +1".
- **Two-IMU racing flights.** Handled by inference-time pairing (above). The two sensors' labels differ by
  0.15–0.82 m/s, and averaging on recordings seen in training hurt by 49 % (`submit.py:227-229`). A
  pair-consistency loss is implemented but off.
- **Bad labels:** 3 drone recordings excluded (inverted post-landing attitude). A label-spike filter is
  implemented (1.2 % of car and 3.1 % of dog windows have spikes above 3× the platform p99, up to 103 and
  113 m/s) but off (`tartan_data.py:537-575`).
- **Window-mean vs centre:**
  - The KF observes the window mean.
  - The scorer integrates with the window-mean quaternion, while training supervises R with the centre frame.
    The two are a median 0.92° apart, p99 16.6° (`tartan_data.py:887-891, 964-972`). The option `r_mean` is off.
- **Short trajectories and padding** are identical in training and inference, and batches are made
  length-invariant.
- **Drone vibration** (found, not fixed in the final model).
  - The six worst test drones carry 45.4 % of the drone AVE and 77× / 176× the 40–70 / 70–100 Hz power of the
    other drones.
  - Injecting 1.44 m/s² rms of 40–99 Hz noise into the val drones raised drone AVE 0.039 → 0.701
    (`tartan_data.py:197-215`). The vibration augmentation built for this is off in the final config.
- **Memorisation:** drone AVE is 0.044 on recordings seen in training and 0.560 on unseen ones, a 12.8× gap
  (`tartan_data.py:255-258`). This gap motivated the attitude and Δv features.
- **IMU time offsets:** not handled in the final model (`sensor_delay 0`).
- **Accelerometer offset on some fast-flight sensors** (2.4 m/s² between the two sensors of one test pair):
  an offset fit exists but is disabled (`--no_offset`).

## Reported results

- **Scores:** public 0.23537, private 0.15088. On the organizers' scoring service, all 89 test recordings:
  0.18874 (README).
- **Per-platform AVE/ATE20:** not stated. **Val score of the final model:** not meaningful (trained on val)
  and not stated.
- **Numbers quoted in code comments** (no clean ablation table):

| Change | Measured effect | Where |
|---|---|---|
| KF fusion on fast drones (09-14 version) | scoring service, full test 0.20368 → 0.20151; public 0.25791 → 0.25380 | `submit.py:176` |
| Window-mean observation model in the KF | fast-10 held-out recordings: −16.3 % → −19.5 % AVE, all 10 better | `kf_apply.py:66-69` |
| Single-recording batch smoother instead of KF (not deployed) | fast-10: −22.4 % vs the KF's −19.5 % | `kf_apply.py:60-61` |
| Pair averaging | 4 held-out fast pairs: summed AVE −2.5 to −3.8 %, 4/4 better; +49 % on pairs seen in training | `submit.py:227-229` |
| Pair-joint batch smoother | 4 held-out pairs: −0.9 % vs KF + average | `submit.py:251` |
| Pair-joint KF (not deployed) | −3.3 % vs fuse-then-average | `submit.py:285` |
| Inference stride ctx/4 vs ctx/2 | −0.6 % | `submit.py:121` |
| Training-style padding of short trajectories | −0.5 to −1 % on 4 of 5 checkpoints | `tartan_predict.py:77` |
| BatchNorm → GroupNorm | BatchNorm collapsed: AVE 0.23 → 0.51 | `tartan_model.py:44` |
| AttNet vs the complementary filter (val drones) | up error 3.4° → 3.3–4.2° (easy 6), 14.0° → 7.6–9.4° (hard 18) | `tartan_model.py:388-392` |
| Released TartanIMU model as a branch (not allowed, not deployed) | zero-shot 1.40 vs their 1.66 on 10 held-out fast flights | `tartan_model.py:1323-1324` |

- **Val → public calibration:** public ≈ 1.0459·val + 0.1401, RMS 0.0015 over six train-only submissions;
  public − val was 0.1573, 0.1525, 0.1482, 0.1521, 0.1489 (`valscore.py:117-128`). Ours is similar: val 0.218
  gave public 0.3777, an offset of 0.160. Their public 0.235 would correspond to a train-only val of roughly
  0.09–0.11 on this map (inferred, crude), against our 0.218.
- **Options built but off in the final config,** so presumably they did not help (no numbers):
  - Encoder and conditioning: prototype MoE, gravity canonicalisation, gravity channels, delta channels,
    per-expert input map and conv kernels, gyro sign canonicalisation.
  - Sequence model and heads: transformer / SSM / TCN sequence backbones, bin-classification head,
    integrator head, label-rotation head.
  - Drone-specific fixes: drone low-pass bottleneck, band-limited second branch, two-pass dynamic compensation
    of the attitude filter.
  - Training tricks: pseudo-labels on test, adversarial recording-ID, SAM, gradient-sign agreement, sensor-pair
    consistency.

## Compared with our model — ideas we do not have yet

Ranked by likely impact for us. Ours: val 0.218 train-only, private 0.237 train+val. Shared with MobilityAI
already: random sub-second phase, platform-balanced and trajectory-uniform sampling, a BiGRU over ~60-s
chunks, 0.1 platform CE, and overlapping-chunk inference with stride about ctx/4.

1. **Physically exact motion-synthesis augmentation.**
   - *What:* separate gravity with the GT quaternion, then apply:
     - time-scaling, s ∈ [1/1.3, 1.3] (v·s, ω·s, a_lin·s²);
     - drone-only amplitude scaling, k ∈ logU[1.4, 2.4] with p 0.5 (v·k, a_lin·k);
     - time-reversed twins for car/dog/human;
     - ±15° random rotation, per-chunk bias and white noise.
   - *Evidence:* no ablation numbers in the repo. The model without reversal was not reversal-invariant (AVE
     0.2 → 5 on fast drones). Test drones are about 2× more dynamic than training drones. 4th place (Haozhe
     Zhou) also re-times and spatially stretches trajectories, so two of the top four teams use it.
   - *Effort:* medium. Our loader has 200 Hz `imu`, `vel_body` and `quat`. We need gravity in the body frame
     from the quaternion, integer or fractional resampling of the frame index, and labels recomputed as the
     mean of the transformed `vel_body`. Rotation, bias and noise are trivial.
2. **A much bigger, full-resolution window encoder that sees ±1 s of neighbouring IMU.**
   - *What:* a 7-block dilated TCN at 200 Hz with 320 channels and no striding (about 4.4 M parameters, against
     our 158 K strided ResNet). `win_pad 200`, so each window is encoded from 600 frames but pooled over its own
     200. Plus an rFFT spectral branch and 24 window statistics.
   - *Evidence:* "single largest architectural win" (`tartan_model.py:1198`), no number. GroupNorm, not
     BatchNorm (BatchNorm collapsed: AVE 0.23 → 0.51).
   - *Effort:* low in code. The compute is high: full resolution × 3× padding × 320 channels makes it GPU-only
     (Kaggle).
3. **A longer schedule, plus EMA.**
   - *What:* 75 k steps × 32 chunks × 60 windows, about 9× our training samples. AdamW 3e-4 with β2 0.95 and
     wd 0.05, warmup 1 k then cosine to 2 %, dropout 0.15, bf16. The EMA 0.999 weights are what ship.
   - *Evidence:* no number. Our own log says training length is still our main lever (100 → 200 epochs gave
     −0.012).
   - *Effort:* EMA is trivial. The schedule costs GPU time.
4. **Learned attitude and integrated-Δv input channels at 200 Hz.**
   - *What:* AttNet (a fixed complementary filter plus a BiGRU residual, supervised with a cosine loss to the GT
     up vector, weight 0.5, with a BCE-trained confidence) feeds gravity-relative per-sample channels and the
     velocity change since the window centre. The channels are confidence-gated and dropped with p 0.2.
   - *Evidence:* hard val drones' up error 14.0° → 7.6–9.4°. Motivation: 73 % of unseen-drone error is the
     within-chunk profile. No score ablation.
   - *Fit with what we have:* our 15 strap-down features per second are the same idea, coarser and
     unsupervised.
   - *Effort:* medium. GT up comes from `quat`.
5. **Kalman/RTS fusion for fast drones, with a window-mean observation model and uncertainty-weighted noise.**
   - *Evidence:* full-test score −0.0022 (0.20368 → 0.20151), public −0.0041. Mean-obs model: fast-10 AVE
     −16.3 % → −19.5 %.
   - *Effort:* medium. About 150 lines of numpy to port, plus an uncertainty head (Laplace NLL, weight 0.3)
     and a drone decision (our platform head can supply it).
   - *Caveat:* the sigmas (1.6 / 1.6), gate 0.6 and speed threshold 2.9 must be re-tuned on our val fast drones
     (`drone_val_0000-0008`), not on test feedback.
6. **Metric-shaped auxiliary losses.**
   - *What:* the ATE20 proxy (20-m GT segments, mean-centred path RMS, weight 0.1574); speed-weighted
     direction loss (0.3); Laplace NLL (0.3); gravity auxiliary (0.5); AVE averaged within each chunk first.
   - *Evidence:* no ablations. The proxy overestimates ATE20 by 1.14× on val.
   - *Effort:* low. `tartan_loss.py:41-102` is self-contained.
7. **Output-head structure.**
   - *What:* direction × softplus speed. A soft context router (mean+max of the window statistics over the
     chunk) blends 4 expert output layers, each with a per-platform speed-bias init. FiLM from the statistics
     embedding, the GRU state and the predicted gravity.
   - *Evidence:* "direction carries 68–76 % of the squared error". No score number.
   - *Effort:* low.
8. **Cheap post-hoc changes.**
   - *What:* a global scale α = 1.02; inference in fp32; pad short trajectories exactly as in training, and
     batch only equal-length chunks.
   - *Evidence:* the padding gave −0.5 to −1 %. No number for α.
   - *Effort:* trivial. Tune α on val.
9. **Exclude 3 recordings with inverted post-landing attitude labels** (`drone_train_0183`, `drone_val_0028`,
   `drone_train_0140`).
   - *Effort:* trivial. Check them in our data first.
10. **Diagnostics worth copying.**
    - Compare drone AVE on seen vs unseen recordings: theirs was 0.044 vs 0.560.
    - Inject 40–99 Hz vibration into the val drones to measure sensitivity (theirs: AVE 0.039 → 0.701).
    - Check reversal and yaw invariance.
    - *Effort:* low, and it tells us where our drone error comes from.

**Not adoptable under our rules:**
- Same-flight two-IMU pair averaging and the pair smoother. They combine two test trajectories (host ruling
  739861). Their evidence was −2.5 to −3.8 % summed AVE on 4 held-out pairs.
- Constants chosen with per-sequence test scores from the scoring service.
