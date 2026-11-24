# Official 9. Lexxxxx — Kaggle private 0.19912

Solo entry by Hao-Ting Ho (Tunghai University, Taiwan). The author directed the work and AI coding agents (Claude Code,
Codex) implemented it (`README.md`). Kaggle private **0.19912, rank 20** (`docs/results.md` says "of 131"; our
`data/lb/private.csv` has 132 rows and agrees on rank 20). Public 0.32793 for the delivered model `a3v20_s42`; the leaderboard column shows
0.32695, the best public over 26 submissions, from the second final `a3v21_s42`.
**Rank discrepancy:** the brief lists them as official #9, but their own docs say "12th in the organizers'
internal evaluation (organizers' reply, 2026-11-19)" (`README.md`, `docs/canonical_numbers.md` §A/§H). This file
does not resolve the difference. Official scoring service, all 89 test sequences: **0.25878**.

**In one line:** a 2.17 M-parameter dilated 1-D ResNet with 5 tokens per window, a BiGRU over 40-window chunks and a
5-s low-pass side branch. Inputs are 25 channels: raw IMU, a gravity decomposition from a slow complementary
filter, and "learned-INS" channels from two small frozen sub-modules (CalNet calibration, AttNet attitude). The head
is a direct velocity head plus a learned-gain physics recursion. The trunk is pre-trained with masked-IMU
reconstruction. Drone augmentation: physics-consistent time dilation and a drag-consistent speed-up for the racing
family.

- **Sources read** (base `external/winners/off09-lexxxxx-github/`, https://github.com/Jadiouo/tartanimu-unified-io,
  commit `4cc4e3f`; and `external/winners/off09-lexxxxx-hf/`, the HF inference package of `a3v20_s42`):
  `README.md`; `docs/canonical_numbers.md`, `results.md`, `chronicle.md` (all 393 lines), `peer_survey.md`,
  `post_competition.md`, `recursion_gain_study.md`, `advice_after_v20.md`, `evidence/README.md`;
  `workflow_playbook.md` (headings only; process, no model content); `report/technical_report.pdf` (all 8 pages);
  `portfolio/onepager_en.pdf`; HF `README.md` and `predict.py`. Code (HF copy = delivered model):
  `unified/fine_context.py` (full), `dense.py` (full), `updir.py` (full), `train_v2.py` (model wrapper,
  `ekf_increments`, `predict`, normalisation, optimiser, yaw augmentation, loss block), `model.py`, plus the headers of
  `calnet.py`, `attnet.py`, `pretrain_dense.py`. The GitHub copies of `dense.py`, `fine_context.py`, `moe.py`,
  `updir.py` and `train_v2.py` differ from HF only by post-delivery experiments from the night of 9/20 (E1 gain
  features, descriptor v2, `v_F0` channels).
- **Not read:** `README.zh-TW.md` (translation), `onepager_zh.pdf`, `docs/index.html`, `report/main.tex` (source of
  the PDF), `local_eval/*`, `cloud/*`, the individual `runs/official/*.csv` (their numbers are tabulated in
  `chronicle.md` §5.1).
- **External links found:** https://huggingface.co/LexHo/tartanimu-a3v20 and https://huggingface.co/LexHo/tartanimu-a3v21
  (weights, exact scored CSVs), https://jadiouo.github.io/tartanimu-unified-io/ (portfolio page),
  https://www.kaggle.com/lexhoooo/competitions.

## Input & preprocessing

- **25 input channels per frame** (`--grav slowdr`; `unified/updir.py` `build_features`, `N_CHANNELS`):
  - raw 6-axis IMU, gravity kept;
  - 8-channel decomposition about the **slow complementary-filter up** (α = 0.005, about 1 s): `a·u`,
    `a − (a·u)u`, `ω·u`, `ω − (ω·u)u`. Median error against GT at α 0.005: car 0.89°, dog 0.53°, human 0.71°,
    drone 3.82°; the fast α 0.05 is better for drone (0.80°) but worse for the others (`updir.py` docstring). For
    comparison, a 20-s accel mean is 0.48° off for car but 8.31° for human;
  - rest reference: `a − f_rest` (3) and the rest window's calmness score (1). The rest window is the 1-s window that
    minimises `|mean|a| − 9.81| + mean|ω| + 0.5·std|a|`;
  - rest up carried to every frame by the AttNet attitude (3);
  - bounded dead-reckoned velocity `v_DR = q·tanh(v/q)`, q = 8 m/s, integrated forward and backward from the rest
    anchor in the anchor frame (3), plus time since the anchor in s/10 (1).
  - Columns 17:23 of the up stream (first two columns of `R_{t→F0}`) are not network inputs; they feed the recursion
    increments.
- **CalNet** (26 k params, `unified/calnet.py`): a 64-d per-recording summary (calm-frame |f| percentiles, calm accel
  mean/std, tilt-consistency residuals, …) → accel scale S (3), bias b (3), gyro time offset τ, and a gyro-axis map
  class: identity, or `R_MAP = (−y, −x, −z)` for the second drone source. It flips only when the logit > 2 and a rule
  agrees. Applied as `acc' = (acc − b)/S`, `gyro' = shift(gyro, τ) @ R_map`. Trained 1 min on train+val GT-fitted
  targets, then frozen.
- **AttNet** (52 k, `unified/attnet.py`): rest-anchored SO(3) gyro integration (small-angle sums in 5-frame blocks,
  log-depth prefix product) with GRU-predicted corrections at 20 Hz (gyro bias, anchor tilt, slow correction rate).
  Supervised by the GT up, 4 min, frozen.
- **Normalisation:** per-channel mean/std over 20,000 random training windows (rng 0); v_DR on a fixed scale (/5 m/s),
  t_since /1 (`train_v2.py` ~l.672–695). Before the fixed scale was added, unbounded v_DR (car drift 10³ m/s) gave a
  normalisation std ≈ 3000 and leaked into car (a3v19 car ATE20 0.421).
- **Physics ceiling, measured:** integrating body-frame accel with GT gravity and GT initial velocity gives val AVE 0.659
  at 1 s (learned model 0.219), 2.23 at 5 s and 6.96 at 20 s. "Sensor error dominates within one second", so
  physics can only supply features (`chronicle.md` 9/10, report §I).

## Architecture

`unified/fine_context.py` `FineContextIMUNet`, delivered flags in report Appendix E. 2,166,242 parameters plus 77,585 in
the frozen sub-modules.

- **Trunk, per window (not continuous):** a 1-D ResNet ported from a public notebook. Conv k7 (25→64) + BN + GELU +
  ResBlock; then ResBlock(64→96, stride 2), (96, dilation 2), (96→128, s2, d2), (128, d4), (128→192, s2, d4), (192, d4).
  Kernel 5, BatchNorm, 200 frames → 25 steps. A continuous 20-s trunk was +0.031 worse (BatchNorm contamination
  0.021 + receptive field 0.014). The trunk is initialised from masked-IMU SSL; the input layer is padded from 14 to 25
  channels with zero-initialised new weights (`--init_trunk dense180_tv_s42.pt --init_trunk_pad`).
- **Window summary:** attention pool + mean + std (576) → LN → Linear 256 → GELU → dropout 0.2.
  **Wide branch** (`--wide`): the window's raw 6 axes plus 2 neighbouring windows each side (5 s), 31-tap 20 Hz
  low-pass FIR, decimated to 50 Hz → CNN 6→32→64→64 → average → zero-initialised Linear(64→256), added to the summary.
- **Fine tokens (`fine = 5`):** trunk output adaptive-pooled to 5 tokens per window → LN → Linear(192→256) → GELU,
  plus a learned phase embedding (5×256).
- **Context:** 2-layer bidirectional GRU, hidden 128, over K·5 = 200 tokens (K = 40 windows), packed to the valid
  length → Linear 256 → softmax pooling over each window's 5 tokens → `features = LN(summary + pooled GRU output)`.
- **Heads:** direct Linear 256→3. **Recursion ("EKF") head:**
  `v_k = ΔR_k v_{k−1} + ΔV_k + K_k (v_direct,k − v_prop,k)`, where `ΔR_k = R_kᵀR_{k−1}` and
  `ΔV_k = v_DR,k − ΔR_k v_DR,k−1` are taken at window-end frames (`train_v2.ekf_increments`), and
  `K_k = σ(Linear([h_k, t_since, rest score, log1p|v_DR|]))` per axis with bias +3, so it starts as the direct head.
  `v_0 = v_direct,0`. The delivered mean gain is ≈ 0.97 (≈3 % propagation). Platform head Linear 256→4, training
  only.
- No MoE and no FiLM in `a3v20`. The second final `a3v21` drops the INS channels and the recursion and adds a FiLM of
  trunk stages 2–4 from a 35-d whole-trajectory descriptor (`moe.py`).

## Targets & losses

- Window targets: the mean of per-frame `vel_body` over 200 frames at any offset (dense sampling; "verified to
  1.8e-15", `dense.py` docstring). One output per window; per-frame supervision was tried three times with no effect.
- **Loss** (report §II-D, `train_v2.py` ~l.1205–1293): vector Huber β 0.05 on the fused output + 0.5 × the same on the
  direct head + 0.5 × BCE on the gain (target 1 when the direct head is closer to y than `v_prop`) + 0.05 × platform
  CE. Sweeping Huber β from 0.25 to 0.05 gave −0.008 on val (curve 0.2235 / 0.2178 / 0.2155 / 0.2137).
- **Yaw direction-only supervision:** identity-source drone samples are rotated about body z with p 0.5, and on
  those the prediction is rescaled to |y| before the loss, so only the direction is penalised (`--yaw_ident 0.5
  --yaw_dironly`).
- Nothing aimed at ATE20 in the delivered model. Tried and rejected: a differentiable ATE20 surrogate at weights
  0.1–3 (monotonically worse), segment/deviation decomposition (+0.004, 70 % of it from ATE20), relative-error and
  log-magnitude losses.

## Training

- **Three stages** (report §II-D): (i) masked-IMU SSL of the trunk on train+val IMU only: dense windows,
  60 masked frames × 14 channels, decoder = ×8 upsample + conv, 3 h. (ii) CalNet (1 min) and AttNet (4 min) on
  train+val labels, then frozen. (iii) Velocity network, 120 epochs on train+val, about 30 min on an RTX 5090.
- **Sampling** (`dense.py`): windows at fresh random frame offsets, in chunks of 40 consecutive windows that never
  cross a trajectory. Each platform is equally likely and each trajectory equally likely within its platform
  (`w = 1/count[platform]`). Short trajectories are masked to their valid length.
- Batch 52 chunks × 40 windows, 160 steps/epoch × 120 epochs. AdamW lr 2e-3, weight decay 1e-4, OneCycle
  (pct_start 0.1), dropout 0.2, grad clip 1.0, AMP fp16. **Last-epoch weights, no EMA.** Seed 42 chosen before
  any seed was scored.
- **Augmentation** (`dense.py` `_sample_dilated`):
  1. **Time dilation, drone only, p 0.5:** resample at rate k ~ U(0.7, 1.5) by linear interpolation;
     `ω' = kω`, `v' = kv`, `f' = k²(f − g·û) + g·û`, with û = GT up in the IMU frame (training only). The
     identity-source racing family is capped at k ≤ 1.2 (`--tdil_fast 0.7 1.2`).
  2. **S-fast, racing family only:** with `--aug_mix`, half of the augmented samples get translation scaling
     s ~ U(1.0, 1.8) instead: `f' = s(f − g·û) + g·û`, `v' = s·v`, gyro and attitude unchanged. This keeps the
     drag-to-speed ratio that T breaks (drag ∝ k², speed ∝ k).
  3. Yaw direction-only augmentation (above).
  4. Random dropout of the inertial channels, p 0.3 (report §II-B).
  v_DR is scaled by k·s and t_since by 1/k inside augmented samples.
- Full flag line (report Appendix E): `--grav slowdr --ekf --ekf_sup 0.5 --att attnet_final.pt --cal calnet_final.pt
  --huber_beta 0.05 --seg_len 40 --init_trunk dense180_tv_s42.pt --init_trunk_pad --wide --yaw_ident 0.5 --yaw_dironly
  --tdil 0.7 1.5 --tdil_fast 0.7 1.2 --sdil_fast 1.0 1.8 --aug_mix --trainval --save_last`, seed 42, width 1.0,
  fine 5, mixer hidden 128.
- Scale of the work: about 500 training runs and about 60 k logged epochs, on local GPU, Kaggle T4 and cloud
  3090/4090/5090; 33 official-service queries; 26 Kaggle submissions.

## Inference

- `predict.py` → `train_v2.predict`: per recording, CalNet → AttNet → derived channels, then the network on chunks of
  K = 40 windows at stride 20. **Each window takes the prediction of the chunk whose centre is nearest**
  (`FUSE = "center"`); the README calls this "averaged", but the code and report §II-E pick. This is worth −0.0044
  on val over non-overlapping chunks (4 seeds). Short trajectories (6/80 val, 8/89 test) are padded and masked.
- Deterministic; no TTA, no EMA/SWA/soup, no post-processing. 85 s on CPU, under 1 min and under 1 GB VRAM on a GPU.
- Tested and rejected: time-warp TTA and phase-jitter TTA (worse), EMA / SWA / soups (0 / cross-run soup collapses to
  0.3459 / 0), test-time training (AdaBN, masked reconstruction).

## Data quirks handled

- **Two drone sources** (`chronicle.md` 9/13; report §I). Only 43 of 282 training drone recordings have IMU frame =
  label frame (the "identity" source: racing, fast, noisy, 10× the noise floor, ~40 s). The other 239 are "upside
  down + a recording-specific yaw offset" (16 signatures; median 1.2 m/s, exactly 60 s). The error sits in the
  identity group (AVE 0.73 vs 0.33). Handled by CalNet's gyro map for the second source; yaw augmentation,
  S-fast and the k cap apply to the identity/racing family only (training recordings labelled with a fitted
  extrinsic, `sig == 6`). Full random body yaw destroys the other source: val 0.677.
- Second drone source: an accel bias of ~2.5 m/s² dominates, and its GT is not a rigid rotation of the IMU frame, so
  the inertial channels are uninformative there (parked).
- **Test drones fly harder than val:** acc_dev90 median 1.88 vs 0.66; at the first official query test drone AVE
  0.844 was 2.05× val and the whole val→test gap was drone.
- **Sprint tail:** #29/#56 (one flight, two IMUs, 17 windows) and #37/#38 (42 windows) carry 43 % of drone AVE, and all
  four are in the public half. Predictions capped near 7.9 m/s, the mean speed of the fastest training trajectory.
  A counterfactual probe (horizontal specific force × 0.5 / 1.5) moved predictions by < 0.3 m/s, so "the models do
  not read drag".
- The external UZH-FPV dataset turned out to be the competition's identity source, test #29/#56 included; deleted
  unused. NeuroBEM was ruled out by the host (#737628).
- A dense-sampler bug let 3.2 % of 20-s segments cross trajectories (fixed 9/11). Scorer conventions: position at the
  window end, attitude at the window middle; the official per-sequence ID = test file index + 1.

## Reported results

| Model (official service, 89 seq.) | Score | car ATE20/AVE | human | dog | drone | 4-sprint Σ AVE |
|---|---|---|---|---|---|---|
| v6 (SSL trunk, T, wide, yaw-dir, train+val) | 0.2702 | 0.337/0.067 | 0.603/0.053 | 0.357/0.077 | 1.274/0.723 | 15.1 |
| a3v16S = v6 + S-fast | 0.2658 | 0.313/0.067 | 0.639/0.055 | 0.357/0.076 | 1.244/0.703 | 12.7 |
| **a3v20 = + CalNet/AttNet channels + recursion (delivered)** | **0.25878** | 0.341/0.070 | 0.582/0.055 | 0.345/0.081 | 1.200/0.675 | 11.8 |
| a3v21 = a3v16S + trajectory FiLM (2nd final) | 0.26306 | 0.346/0.072 | 0.632/0.054 | 0.343/0.076 | 1.225/0.687 | 12.2 |
| a3v22 = a3v20 + FiLM | 0.26359 | 0.355/0.075 | 0.606/0.055 | 0.375/0.083 | 1.151/0.689 | 13.1 |

- Delivered: macro ATE20 0.61704, AVE 0.22017, RTE 0.95368. Drone ≈ 68 % of the score. Kaggle public 0.32793 /
  private 0.19912; a3v21 public 0.32695 / private 0.20722.
- **Seed noise:** a3v20 seed 43 scores 0.26933, a3v16S s43 0.27336, v6 s43–45 0.2792 / 0.2793 / 0.2809. Pooled seed sd
  ≈ 0.0056, so the two step gains (0.0044, 0.0070) are each below 2 sd.
- **Development ladder on val** (train-only models, official scorer on val; all-zero = 1.015):
  dense windows + 20-window GRU 0.232 (day 1: GRU −0.056, dense windowing −0.036) → `fine=5` −0.0121 (0.219) →
  all3 = slow gravity channels (−0.0053 alone, −0.0057 over 8 seeds) + Huber β 0.05 + K 40 (−0.009 vs K 20) → 0.2096 →
  masked-IMU SSL −0.014 (3 seeds, sd 0.001; calm drones 0.376 → 0.332) → 0.1962 → time dilation 0.7–1.5 −0.015 (fastest
  drone quintile −24 to −27 %) → 0.1806 → wide + yaw-direction supervision 0.1770.
  Late twins: S-fast 0.1784 (ATE20/AVE car .363/.089, dog .397/.081, drone .784/.317, human .509/.065);
  recursion recipe 0.1821; trajectory FiLM 0.1746 / 0.1770 (s42/s43).
- **Official steps:** SSL + train+val 0.2837 → + time dilation (with SSL lengthened 90 min → 3 h; not separated)
  0.2687. Folding val into training −0.02. Also worse on official: SSL 3.3× 0.2868, JEPA 0.2973, synthetic flights
  0.3010 (vs base 0.2831), NeuroBEM fine-tune 0.2819 (vs 0.2702).
- **Negative results** (`chronicle.md` §6): 60-window context +0.015 (training loss keeps falling: memorisation);
  Transformer mixer +0.049; MoE in four placements 0; GroupNorm +0.008; capacity ×0.5/×1.5 0; 180/240 epochs null;
  EqNIO O(2) frame +0.24; full yaw + speed-density reweighting a3v10 official 0.2881; 3× oversampling of aggressive
  flights worse; differentiable ATE20 surrogate worse; EMA/SWA/soups null.
- **Recursion study** (`docs/recursion_gain_study.md`): the gain is "one knob with one trade-off". Gain ≈ 1 = no
  physics (val 0.1798); 0.97 = delivered (tail −0.9 m/s, in-distribution +0.004); 0.60–0.88 = +0.01 lag on every
  platform (val 0.188–0.191).
- Distance to AxisTilted2 (official 0.2156): 84 % of it is drone AVE, and about 61 % of that sits on the 41 ordinary
  drone flights (`docs/results.md` §4).
- **After the deadline** (late, unranked, steps chosen with test feedback; `docs/post_competition.md`): thisray's
  published physics post-processing chain on top of `a3v20` gives public 0.22671 / private 0.14372 (from
  0.32793 / 0.19912). The author's own half-strength ground correction then gives 0.22468 / 0.13957, and per-window
  uncertainty weighting in the smoother 0.22342 / 0.13903 (≈ 0.178 full test, by their conversion).

## Compared with our model — ideas we do not have yet

Our val 0.218 vs their train-only twins 0.175–0.182; private 0.237 vs 0.199. The gap is about 0.04 on both, so val
tracks it here. Their twin is ahead on every platform (ATE20/AVE): car .363/.089 vs ours .50/.114, dog .397/.081 vs
.46/.092, drone .784/.317 vs .96/.388, human .509/.065 vs .56/.085. Their trunk SSL saw val IMU, worth about 0.002
of optimism by their estimate.

**Largest measured gain in the repo, but not this team's method:** thisray's physics post-processing took their
private score from 0.199 to 0.144 (see `06-thisray.md`). The steps were selected with test feedback, the 267-parameter
readout is thisray's (CC-BY-NC), and whether that is compatible with our "one network, no ensembles" rule needs a
decision.

Ranked, own ideas:

1. **Physically consistent time dilation for drones** (k ~ U(0.7, 1.5), p 0.5, `f' = k²(f − g·û) + g·û`, ω and v × k).
   Evidence: val −0.015, fastest drone quintile −24 to −27 %; official 0.2837 → 0.2687 (confounded with longer SSL).
   Corroborated by ilytix (val −0.013, public −0.022) and Bharath Shankar (full test 0.295 → 0.270, k up to 2.0;
   `docs/peer_survey.md`). Caveat: it raises the straight-sprint tail, hence the 1.2 cap on the racing family.
   Effort: medium-low. Our sampler already re-cuts windows with exact labels; this adds fractional-index
   interpolation and a per-frame GT up from the quaternion (training only).
2. **Gravity-decomposition input channels from a slow complementary filter** (+8 channels into the CNN). Evidence:
   −0.0053 / −0.0057 val (8 seeds); ilytix's 3 gravity channels gave public −0.065. Our strap-down features take
   gravity from the 64-s chunk mean, which drifts on human/drone (8.31° for human over 20 s, `updir.py`). Effort:
   low: one filter pass per recording, cached; 6 → 14 input channels.
3. **Masked-IMU self-supervised pre-training of the CNN trunk** on train+val IMU (60 masked frames × 14 channels, dense
   windows). Evidence: val −0.014 (3 seeds, sd 0.001), largest on calm drones; the author reads it as stopping
   trajectory memorisation. Scaling it 3.3× or using JEPA was worse. Effort: medium-high: an extra stage of about 3 h
   on a 5090, so Kaggle GPU for us.
4. **Five tokens per window into the GRU** (adaptive pool + learned phase embedding; softmax pooling back to one
   feature per window). Evidence: val −0.0121; anything from 1 to 25 tokens is a plateau. Effort: medium; the GRU
   sequence gets 5× longer.
5. **Shorter training context (K = 40 instead of 64).** Evidence: K 20 → 40 −0.009, K 60 +0.015 with training loss
   still falling (memorisation); Bharath Shankar found 32 best and 128/256 worse. ilytix, ENIO and AxisTilted2 use 64,
   so this is unsettled. Effort: trivial (one flag; keep overlap inference).
6. **Wide 5-s low-pass branch and yaw direction-only augmentation on the identity drone source.** Evidence: R3 (wide)
   val 0.1808 → with yaw-dir 0.1770; hold-out −0.10 (2/2). Effort: medium; the yaw part needs a per-recording
   identity-source label from a fitted extrinsic.
7. **Trajectory FiLM from a 35-d whole-recording descriptor.** Evidence: val 0.1784 → 0.1746 / 0.1770 (2 seeds);
   official −0.003 (a3v21 vs a3v16S, at noise level); not additive with the INS channels (a3v22 0.26359). Effort:
   medium.
8. **Gyro-axis map for drone source 2.** Our strap-down features integrate the gyro assuming it shares the
   accelerometer's frame, which is false there (CalNet `R_MAP = (−y,−x,−z)`; ilytix: y/z flipped on 24 of 48 val
   drone flights). `calnet._tilt_consistency`, the residual of `du/dt = −ω×u` on the low-passed accel direction, picks
   the map without labels. Evidence: indirect (CalNet oracle on the badly calibrated family: dead-reckoning error
   2.4–5.2 → 0.17–0.72). Effort: low-medium.
9. **S-fast (drag-consistent speed-up, racing family).** Evidence: official −0.0044, mostly from the four sprints
   (Σ AVE 15.1 → 12.7), which are all in the public half; the author says it did not move the private rank. Effort:
   medium. Low priority.
10. **CalNet/AttNet channels + learned-gain recursion head.** Evidence: official −0.0070, but val +0.004 and a doubled
    seed range (0.259–0.269); the author closed this line. Effort: high. Not recommended.

Confirmed by their negatives, so not worth our time: EMA/SWA/soups, MoE, Transformer mixer, rotation augmentation
with full supervision, ATE20 surrogate loss, TTA, more epochs past their schedule, external or synthetic data.
