# 5. AxisTilted2 — private 0.15720

Official organizer ranking: 4 (see [README.md](README.md)). Authors: Sanjayan Sreekala, Chinmayan Pradeep (independent).
Kaggle submission 56287620: public 0.27765, private 0.15720 (private score also listed in
`08-bharath-shankar/EXPERIMENTS.md:499`).

- **Sources read** (repo root `external/winners/05-axistilted2/`, cloned from
  https://huggingface.co/AxisTilted2/tartanimu-iros2026): `README.md`, `FROZEN_PACKAGE_README.md`, `selection.json`,
  `training_selection.json`, `training_manifest.json`, `training_cv_summary.json` (all OOF numbers below),
  `training/frozen_source_manifest.json` (file list of the training archive), `artifact_manifest.json`,
  `source_manifest.json`, `release_files.sha256.json`, `requirements.txt`, `*.csv.json` receipts, `verification/**`,
  `scripts/infer_candidate.py`, and every module in `tartan/` (model, calibrated, sensor, kalman, transport, research,
  inertial_features, data, train, evaluate, infer, frame, conventions, motion_augmentation, acceleration, canonical,
  gravity, hybrid, representation, feature_mixture, geometry_learning, trajectory_memory, transfer_bins, artifacts, io).
- **Not available locally:** `report.pdf` (technical report), `model.pt` (holds the exact config) and
  `training/frozen_source.tar.gz` (the training entry points `scripts/run_combination_cv.py`,
  `config/combination_*_20260916.json`) are git-lfs pointers. So **all hyperparameter values (channels, hidden size,
  loss weights, batch size, LR, rotation degrees) are not stated** in what we have; only the code paths are.
  `tartan/train.py` is an older single-run harness (train → val selection → train+val continuation), not the final
  3-fold CV runner.

## Input & preprocessing

- 200 Hz raw 6-axis IMU, gravity kept. Raw channels divided by fixed constants `[9.81]*3 + [π]*3`; no
  data-dependent per-channel normalisation (`tartan/model.py:15`, `:110`).
- 46 hand-made **per-second statistics** (z-scored with train-split mean/std, `tartan/data.py:78-94`): per-channel
  mean and std, mean/std of |acc| and |gyro|, and log1p band energies of the demeaned signal in 5 bands
  (1-3, 3-8, 8-20, 20-50, 50-101 FFT bins) × 6 channels (`tartan/model.py:24-34`).
- **Spectrogram branch**: for each second a 3-s neighbourhood (prev/cur/next, edge-clamped), STFT window 128 / hop
  50 with Hann, `log1p(20·|X|)`, 2-D CNN 6→24→48→64 (stride 2 along frequency), centre frames pooled mean+std →
  MLP, added to the statistics embedding (`tartan/inertial_features.py:51-94`).
- **Learned sensor calibration** (`SensorCalibration`, 86,610 params, `tartan/sensor.py:16-64`): dilated conv stack
  at 200 Hz (6→16→32→64→128, kernel 7, dilations 1/4/16/64, time-local GroupNorm) → 18 parameters at 20 Hz, smoothed
  over ~1 s: gyro misalignment rotation (≤0.15 rad), gyro bias (≤0.2 rad/s), gyro scale (±10 %), a softmax **lag
  mixture of the gyro over shifts 0, −5, −10, −20, +5 samples** (0 to −100 ms, +25 ms), a gravity direction (seed
  −acc/|acc| at 20 Hz + learned correction), gravity and gyro log-variances, and a "body-convention" logit.
  Supervised separately (4000 steps, `training_manifest.json`) with GT relative rotations over 0.1-2 s horizons,
  GT gravity direction, NLLs and a convention BCE; only body-convention records, drone weight 2
  (`tartan/sensor.py:76-104`); then frozen inside the checkpoint (`tartan/calibrated.py:24`, `:42-45`).
- **Physics / strap-down**: inside the smoother, the corrected gyro is integrated at 200 Hz (Rodrigues increments,
  parallel prefix products) and 20 Hz accel is rotated into each second's start frame and trapezoid-integrated, for
  each 1-s window plus 10 samples of the next second (`tartan/kalman.py:32-60`). Optional decoder features from the
  calibration: g/9.81, (a+g)/9.81 (gravity-free accel), corrected gyro, gyro correction, log-variances, convention
  probability (`tartan/calibrated.py:75-76`, `:98-100`). Whether these feature switches were on in the final config:
  not stated (README says the calibration "supplies gyro corrections, gravity direction and confidence" to the smoother).

## Architecture

Final class `CalibratedIMU` (`selection.json`), 3,549,642 parameters (README). Inheritance:
`UnifiedIMU` → `ResearchIMU` → `SpectrogramIMU` → `CalibratedIMU`.

- **Encoder**: strided conv stages (kernel 7, masked GroupNorm, SiLU) + dilated residual blocks, output at 20 Hz
  (`tartan/model.py:55-121`). Channel widths, strides and dilations: not stated (config in `model.pt`).
- **Temporal context**: tokens average-pooled 20 Hz → 4 Hz (`recurrent_pool=5`), concatenated with the per-second
  statistics/spectral embedding, **2-layer BiGRU at 4 Hz** (fp32, packed) (`tartan/model.py:112-129`; README).
  64-s contexts in training and inference (`FROZEN_PACKAGE_README.md`).
- **Decoder at 20 Hz**: [GRU output (upsampled), local CNN features, stat embedding] → MLP 192→128 → shared velocity
  head + **4 zero-initialised residual expert heads mixed by a softmax gate** computed from the GRU output and the
  stats (`tartan/model.py:96-134`). Window output = mean of the 20 dense velocities of each second (`:139`).
- **Platform handling**: the gate is trained with cross-entropy against the platform label at 4 Hz (training only)
  (`tartan/model.py:193-196`); README: "platform-supervised internal gating (signal-only at inference)".
- **Differentiable inertial smoother** (the "Kalman" in the run tag): per second a 9-state linear-Gaussian model
  (body velocity, body accelerometer bias, body gravity). Transitions come from the corrected gyro and raw accel;
  observations are the neural window velocity (learned per-second SD ≥ 0.03 m/s) and the sensor module's gravity
  (SD from its log-variance); learned process noise for velocity/bias/gravity; broad velocity prior and bias prior
  SD 1 at the first state. Solved exactly (MAP = RTS smoother) in float64 by parallel cyclic reduction of the
  block-tridiagonal system, differentiable end to end (`tartan/kalman.py:14-29`, `:63-112`). A per-second noise
  head on the decoder features gives the SDs and a blend weight α = sigmoid(logit) × convention probability; output
  = raw dense + α·(smoothed − raw dense) (`tartan/calibrated.py:109-121`). α starts at sigmoid(−2)≈0.12
  (`:30`).
- Research variants present in the code but not the final artifact (no results in the repo): Transformer instead of
  GRU, frequency-split stem, preintegration features, a gravity/transport least-squares head, canonical
  gravity-aligned frame, geometry teacher-student, Haar + multi-scale feature mixer, signed velocity-bin head with
  first-order meta-learning across "families", a full-trajectory memory GRU on frozen features.

## Targets & losses

- Dense targets at 20 Hz = mean of 10 raw `vel_body` samples (exactly reproduces the 200-sample window mean);
  rotation labels at sample 10k+5 (`tartan/data.py:63-65`).
- Base loss (`tartan/model.py:165-197`):
  - window term: Charbonnier `sqrt(|e|²+ε²)−ε` on the per-second velocity error;
  - dense term: Huber (δ = `dense_beta`) on the 20 Hz error norm, weight `dense_weight`;
  - **integrated displacement term**: dense error rotated to world with GT rotation, cumulative sum, mean
    displacement error over several horizons divided by the horizon (`integrated_horizons`), weight ramped in over
    the first 10 % of training;
  - gate cross-entropy against platform, weight `gate_weight`.
- **Segment ATE loss (the selected "segments" arm)**: for every complete official 20-m scoring segment that lies
  inside a training crop, integrate the predicted per-second velocities with GT window-midpoint rotation and the
  official `dt`, centre, align with an SVD (Umeyama) rotation computed without gradient, and penalise the RMS
  residual — i.e. the leaderboard ATE20 computed in the loss (`tartan/research.py:167-211`, weight ramped,
  `:214-219`). Segments come from a precomputed geometry cache (`geo['bounds']`).
- Smoother losses: 0.1 × Charbonnier on the **raw** (pre-smoother) window velocity, so the network stays a good
  observation, plus 0.002 × Gaussian NLL training the observation SD (`tartan/calibrated.py:127-139`).
- Loss weights, horizons and ε: not stated (config not available).

## Training

- Data: 475 labelled trajectories (train + val). Model selection by **3 "family-grouped" folds** over all 475
  (families = related recordings; computed by a script in the LFS archive); final weights = one fresh fit on all
  475, no fold averaging (`FROZEN_PACKAGE_README.md`, `selection.json`).
- Schedule of the final run (`training_manifest.json`): 16,000 base updates + 4,000 continuation updates (one of 4
  arms: control / segments / speed / combined) + 4,000 sensor-calibration updates; seed 20265441; whole CV + refit
  budgeted at ≤10 GPU-hours on a rented BF16-capable GPU (type not stated; `train.py` defaults to a
  `single_run_4090` directory, so probably an RTX 4090 (inferred)). Inference was run on an RTX 3090.
- Sampling (`tartan/data.py:115-146`, `tartan/research.py:150-165`): platform drawn uniformly, then a trajectory
  uniformly within the platform, then a crop of `context` seconds from a random-phase partition (block containing a
  uniform anchor). Crops start on whole seconds, so there is **no sub-second phase-shift augmentation**. Optional
  mixed context (half the crops 8/16/32 s) exists; use in final: not stated. Batches bucketed by crop length.
- Augmentation: random 3-D rotation of IMU and labels up to `rotation_degrees` (`tartan/train.py:174-175`,
  `tartan/model.py:142-162`; value not stated). Drone-only rotated "frame views" with optional consistency loss
  (`tartan/frame.py:64-93`) and convention-aware augmentation (body records: any rotation; world-like records: yaw
  only) (`tartan/conventions.py:11-41`): use in final not stated. **Time-scale ("speed") augmentation** — replay at
  factor s, gyro × s, non-gravity accel × s², velocity × s, gravity from the GT quaternion
  (`tartan/motion_augmentation.py:33-70`) — was tested as an arm and **rejected** (see results).
- Optimiser (`tartan/train.py:43-49`, `:244-252`, `:291-294`): AdamW, no weight decay on norms/biases/heads;
  warm-up then cosine to 3 % of the peak LR; the continuation phase uses a fresh AdamW (moments reset) and its own
  cosine from `continuation_lr` to `continuation_min_lr`. Gradient clipping; BF16 autocast for the network, fp32
  geometry, fp64 solver (`tartan/frame.py:9-19`). **EMA of weights, decay 0.995** (README; `tartan/train.py:56-59`).
  LR values, batch size: not stated.

## Inference

- Offline, per trajectory: 64-s contexts at stride 32 (plus one end-aligned chunk), overlap-weighted with
  w = 0.1 + sin²(π(i+0.5)/n) (`tartan/evaluate.py:43-46`, `:55-97`). BF16 on CUDA.
- EMA weights; no TTA (yaw TTA code exists but the loader refuses anything but yaw 0, `tartan/artifacts.py:37`), no
  ensemble, no fold averaging, no output scaling (`:35-36`), no test-time adaptation.
- Full test in ~10 s / 0.52 GB on an RTX 3090; 57 s on a Mac CPU. GPU vs GPU outputs differ by 0.0004 m/s mean
  (BF16/cuDNN) (`verification/`).

## Data quirks handled

- **Coordinate conventions**: training records are labelled body (0), world-like (1) or ambiguous (2)
  (`coordinate_kinds_path`, built by a script in the archive). For world-like (drone) records the accelerometer is
  in released world axes and the gyro differs from them by the proper flip diag(1, −1, −1)
  (`tartan/conventions.py:11-32`). The sensor module learns a body-convention probability from raw IMU
  (`tartan/sensor.py:101`), calibration supervision uses body records only (`:79`), and the smoother blend α is
  multiplied by that probability, so physics is switched off for world-like records (`tartan/calibrated.py:120`).
  Option to balance the two drone conventions in sampling (`tartan/conventions.py:65-66`).
- **IMU↔label time offsets**: learned gyro lag mixture over 0…−100 ms and +25 ms (`tartan/sensor.py:47-53`); aimed at
  offsets (inferred). Accelerometer bias: a correction head bounded at 3 m/s² because "the fitting-side bias diagnostic
  reached magnitude 2.50 m/s²" (`tartan/acceleration.py:34`; that module is not in the final class).
- Two-IMU racing flights, drone-B gyro sign as such, filtering: not stated beyond the above.

## Reported results

| | score | macro AVE | macro ATE20 |
|---|---|---|---|
| Kaggle public / **private** | 0.27765 / **0.15720** | | |
| organisers' all-89 test tool | 0.21556 | 0.17614 | 0.56008 (RTE 0.82921) |

3-fold family-grouped OOF over all 475 labelled trajectories, official formula (`training_cv_summary.json`;
"not a blind estimate" because the data had been consulted before). Not comparable to our val-only numbers.

| arm (after 16k base) | OOF score | macro AVE | macro ATE20 | car AVE/ATE | dog AVE/ATE | drone AVE/ATE | human AVE/ATE |
|---|---|---|---|---|---|---|---|
| base (no continuation) | 0.16477 | 0.11351 | 0.5624 | 0.113/0.577 | 0.069/0.387 | 0.203/0.674 | 0.069/0.612 |
| control (+4k plain) | 0.16414 | 0.11326 | 0.5590 | 0.113/0.577 | 0.070/0.380 | 0.201/0.668 | 0.069/0.612 |
| **segments (+4k segment-ATE loss), selected** | **0.16176** | 0.11355 | **0.5387** | 0.113/0.570 | 0.071/0.335 | 0.203/0.659 | 0.068/0.591 |
| speed (+4k time-scale aug) | 0.16679 | 0.11625 | 0.5607 | 0.114/0.603 | 0.071/0.390 | 0.215/0.680 | 0.066/0.570 |
| combined (segments + speed) | 0.16416 | 0.11689 | 0.5361 | 0.113/0.582 | 0.071/0.340 | 0.217/0.664 | 0.067/0.559 |

- Segments vs control: −1.45 % score, improved all 3 folds (−0.9 %, −1.2 %, −2.5 %), ATE20 −3.6 %, AVE flat;
  dog ATE20 −12 %. Acceptance rule: ≥2 improving folds, no fold worse than 2 %, no platform worse than 5 %, macro
  AVE no worse than 1 % (`training_manifest.json`, `training_cv_summary.json` "checks").
- Speed augmentation: +1.6 % worse; drone AVE +6.5 % worse, human better (AVE −4 %, ATE20 −7 %). Combined arm did
  not beat segments alone.
- Continuation itself (control vs base): −0.4 %.
- OOF AVE by true speed (segments arm): 0.017 m/s below 0.05 m/s, 0.089 at 0.05-0.5, 0.131 at 0.5-2,
  0.419 above 2 m/s (3,816 windows).
- No ablation numbers for the smoother, the sensor module, the spectrogram branch or EMA are in the available files
  (they may be in `report.pdf`, which we do not have).

## Compared with our model — ideas we do not have yet

Ranked by likely value for us. Evidence is their OOF unless noted.

1. **ATE20 computed inside the loss on official 20-m segments** (detached Umeyama rotation, GT midpoint rotation,
   official dt). Their best-evidenced gain: −1.45 % score, −3.6 % ATE20, all folds better, as a 4k-step fine-tune.
   ATE20 is 40 % of the score and our ATE20 is weak (val 0.50/0.46/0.96/0.56). Effort: medium. Reuse the segment
   logic of `src/timu/official_metric.py` to cache segment bounds per training trajectory; our 64-s chunks contain
   complete 20-m segments for car/drone and many dog/human ones; the loss acts on our per-second outputs.
2. **Differentiable inertial smoother on top of the network** (9-state velocity/bias/gravity, learned noise,
   learned blend α that can switch it off). Their core component, but no ablation in the repo. Bharath (8th) found
   1-s strap-down propagation 2-5× worse than the network and smoothing harmful; the learned α and noise are what
   avoid that here (inferred). Effort: high (~300 lines, float64 block-tridiagonal solve, needs calibrated gyro and
   gravity to work).
3. **Separately supervised sensor-calibration network** (gyro bias/scale/misalignment, gyro time-lag mixture,
   gravity direction with uncertainty, convention probability), trained on GT relative rotations and gravity, then
   frozen. Our 15 strap-down features use raw gyro and a chunk-mean gravity; feeding them calibrated gyro and a
   learned gravity, or adding its outputs as features, is the cheaper half of idea 2. Effort: medium-high. No
   ablation numbers.
4. **Convention-aware physics**: they treat drone records whose accel is in world axes (gyro = diag(1,−1,−1) of it)
   differently and gate physics off there. Our strap-down features assume body convention everywhere. Effort:
   medium (label train records by a fit to GT, then gate or flip the physics features). No ablation numbers.
5. **Multi-horizon integrated-displacement loss** (world-frame, GT rotation, ramped in). Cheap (we have GT
   rotations). No ablation here; Bharath found the same idea neutral to −0.005 on val, so test it together with idea 1.
6. **Finer recurrent rate and dense decoder**: BiGRU at 4 Hz and a 20 Hz decoder (we run the GRU at 1 Hz with a
   10-sub-step auxiliary head). Effort: medium (encoder rework). No ablation.
7. **Per-second band-energy statistics + spectrogram branch** added to the recurrent input. Effort: low-medium. No
   ablation.
8. **EMA (0.995) and a two-stage schedule** (long base, then a short continuation with a fresh optimiser). Plain
   continuation gave −0.4 %; EMA unmeasured. Effort: trivial.
9. **Platform-gated residual expert heads** (4 heads, soft gate supervised by platform CE). We only have a platform
   CE side head. Effort: low. No ablation.
10. **Selection by 3-fold grouped CV over all 475 trajectories** with explicit acceptance rules instead of the
    single val split. Effort: 3× compute; it would make our ±0.005 decisions less noisy.
11. Bigger model (3.55 M parameters vs our ~0.7 M (inferred)). Our hidden-256 run gave only −0.001, so this is low
    priority.

Not worth copying, by their own evidence: physics-valid time-scale augmentation (+1.6 % worse OOF, drone worse)
— note that Bharath (8th) found the opposite on the test set. No sub-second phase shift (we already have it). No TTA.
