# Official 8. ENIO — Kaggle private 0.19015

Team `ENIO` (Kaggle account `arattan7272`; University of Michigan per the brief, not stated in the repo). Official
organizer top-10 #8 (per the brief; the repo states no rank). Kaggle private **0.19015, rank 17/132**; public
leaderboard column 0.32922 (rank 20, 64 submissions). Both from our leaderboard exports `data/lb/private.csv`
(line 17; no header, sorted, so line = rank) and `data/lb/tartan-imu-challenge-iros2026-publicleaderboard-2026-11-24T09:09:30.csv`.
The repo itself states only the official scoring-service number: **0.25650 on all 89 test sequences**.

**In one line:** a 5.38 M-parameter SO(3)-equivariant vector-neuron ResNet ("LN-ResNet") per 1-s window, a plain
2-layer BiLSTM over 64-window chunks (+7 context windows each side) that also reads hand-made vibration and
turn-kinematics features, learned output frame adapters for mirrored drone IMUs, EMA weights, and a deterministic
per-trajectory **turn-kinematics speed gate** that rescales fast aerial trajectories (−0.0046 official).

- **Sources read** (base `external/winners/off08-enio/`, a clone of https://huggingface.co/arattan7272/tartanimu-lnresnet,
  one commit `e3efb57`, 2026-10-13): `README.md`, `config.json` (full `train_args` + `model_cfg`),
  `ln_resnet_unified.py` (all 859 lines), `infer.py`, `physics_gate.py`, `requirements.txt`, `SHA256SUMS`.
- **Not available:** `ENIO_TartanIMU_Report.pdf` is a git-lfs pointer (131 bytes; the real file is 252,446 bytes), so
  the report's ablations, per-sequence tables and compliance text could not be read. `model.pt` is also a pointer.
  **No training script is released**: loss, sampler and augmentation details below come only from the key names in
  `config.json` and are marked as such. Files the code refers to are not in the repo: `TARTANIMU_MODEL_PLAN.md`,
  `TARTAN_STEP1_REPORT.md` (drone frame audit), `drone_heading.py`, `tartan_ate20_training/models_equivariant_vector_gru.py`,
  `runs/drone_frame_labels.csv`.
- **External links found:** only the HF repo itself.
- **Third-party note:** Lexxxxx's survey (`external/winners/off09-lexxxxx-github/docs/peer_survey.md`) lists this repo as a
  "public-only entry" with 0.30682, and 0.34058 with the gate. Those are not public LB scores (computed): 0.30682 is
  exactly v19's official full-test result scored with the ATE20 and RTE columns swapped, the error that commit
  `e3efb57` fixes (macro AVE 0.21627, macro RTE 1.01602, both derived from the README's aerial deltas). Do not use
  them.

## Input & preprocessing

- Inference reads only `imu` (N, 6) per `.npz` plus the window order from `index/test_windows.csv` (`infer.py`).
- **Normalisation:** fixed physical scales, no data statistics: accel / 9.81 (`acc_scale = GRAVITY`), gyro / 1.0
  (`LNResNetUnified.backbone`). Gravity stays in the accel signal; no gravity estimate, no gravity removal, no
  strap-down integration in the submitted config (`gravity_head: false`, `heading_features: false`).
- **Equivariant input:** three vector channels per frame `[a, ω, a×ω]` (shape B,3,3,T) and six invariant scalars
  `|a|, |ω|, a·ω, |a×ω|, t, |t|` (t = position inside the window in [−0.5, 0.5) in sequence mode).
- **Hand-made per-window features (raw axes, not equivariant), fed only to the BiLSTM** (`ln_resnet_unified.py:678–761`):
  - Multi-band vibration covariance, 66-d: bands from successive moving-average differences with kernels 3/9/25
    (≈65, 22, 8 Hz); per band the trace-normalised accel covariance (6), gyro covariance (6), accel–gyro
    cross-covariance (9) and log RMS (1). Multiplied by the network's own drone probability (`hf_gate_drone: true`).
    Docstring: vibration is body-fixed, so its principal axes carry heading even in world-frame IMU streams.
  - Turn-kinematics speed cue, 9-d: window-mean f and ω averaged over spans of 1, 5 and 11 windows;
    `ac = sqrt(max(|f|² − g², 0))`, `v̂ = ac / max(|ω|, 0.2)`; features `log1p(v̂)`, `ac/g`, `|ω|`. In a steady
    turn the non-gravity acceleration is ω×v. Docstring: trajectory-level correlation 0.87 with speed on body-frame
    drones.
- Code comment (unused gravity head): the naive gravity direction (window-mean accel) is off by 6.4° median / 25° p90
  on val drones.

## Architecture

- **Backbone "LN-ResNet"** (`LNResNetUnified`, 5.38 M parameters total per README): vector-neuron (VN) network where
  every temporal conv shares its weights across x/y/z and has no bias, so `f(Ra, Rω) = R f(a, ω)` for a constant
  rotation R. Stem `VNConv1d(3→32, k7)` + VN leaky ReLU (slope 0.2); scalar stem `Conv1d(6→32, k5)`.
- 4 stages, vector and scalar widths 32/64/96/128, 2 `VNResBlock`s per stage, kernel 5, dilations (1,2), (2,4), (4,8),
  (8,16); ×2 average pooling between stages, so 200 frames → 25 tokens per window (inferred: 200/2³).
  `VNResBlock`: per-time-step invariant norm, VN conv, VN leaky ReLU, 8 cross-product ("Lie bracket") channels,
  sigmoid gates computed from invariant scalars and log vector norms, zero-initialised second conv.
  The scalar stream gets invariant features of the vector stream each stage: Gram entries of 8 projected channels
  plus 4 triple products (triple products flip sign under reflection, so the scalars can sense frame handedness).
- `local_norm: true` in `model_cfg`: normalisation per time step, no BatchNorm, so a prediction does not depend on the
  chunk length. In sequence mode the backbone runs over the whole chunk as one signal (T = L·200), so the conv
  receptive field crosses window boundaries (inferred from `forward_windows`).
- **Per-window pooling:** invariant attention pooling, 4 heads, logits from scalar features and t, |t| →
  4×128 vectors and 4×128 scalars per window.
- **Cross-window context:** 2-layer bidirectional LSTM, hidden 256 (`window_rnn: "std"`, deliberately NOT
  equivariant). Input per window = LayerNorm of [256 scalars, log norms of 16 projected vectors, their raw xyz (48),
  vibration features (66, × p_drone), speed features (9)]. Outputs are zero-initialised residuals onto the vector and
  scalar tokens. Training and inference chunks: 64 windows + 7 context windows each side (≈78 s).
- **Heads:** velocity = Σ_m coef_m(ctx)·u_m over 16 equivariant output vectors with invariant coefficients from an
  MLP 512→256→128. Then 5 **frame adapters**: learned 3×3 maps initialised to identity, flip-y, flip-x, swap-xy,
  anti-swap-xy, mixed by softmax weights from ctx (breaks equivariance on purpose: "most drone trajectories are
  recorded in a mirrored IMU frame relative to their labels", module docstring). Training-only heads: platform
  logits (4), sensor-frame velocity `vel_input` (strictly equivariant, no adapters), world-frame-IMU-stream logit.
- **Platform handling:** `n_experts: 1`, no MoE, no routing. The platform head's drone probability is used at
  inference in exactly one place: it scales the vibration features before the BiLSTM (README).
- Built but off in the submitted config: equivariant cross-window attention mixer, equivariant vector-GRU, MoE gated
  by platform probability with hard routing, log-speed scale head, gravity head, absolute-axes residual,
  sub-window supervision.

## Targets & losses

- Target: mean body-frame velocity of each 1-s window, one output per window (`sub_windows: 1`, so no dense
  sub-window targets; the code docstring argues for them but the submitted run does not use them).
- **Main velocity loss: not stated** (no training code).
- Auxiliary weights in `config.json` `train_args`: `platform_loss 0.05` (CE), `frame_weight 0.1` with
  `frame_labels runs/drone_frame_labels.csv` (inferred: supervises the world-frame logit), `input_weight 1.0`
  (inferred: loss on the sensor-frame velocity head). Off: `gravity_weight 0`, `physics_weight 0`,
  `log_speed_weight 0`, `scale_cons_prob 0`, `seq_weight 0`, `distill_npz null`.
- Nothing ATE20-specific is switched on (`seq_weight 0`; inferred: a sequence-level loss). The vector-GRU docstring
  mentions a separate `tartan_ate20_training` project that is not in the repo.

## Training

- Data: train + val (`train_splits: ["train","val"]`, `val_split: "none"`); no external data or pretrained weights
  (README).
- 32,000 steps, batch 6 sequences, lr 1e-3, weight decay 1e-4, warm-up 1,000 steps, grad clip 1.0, no accumulation,
  **EMA 0.999**; the released weights are the EMA at step 32,000 (README). Optimiser type and the schedule after
  warm-up: not stated. Seed 0, TF32 off. About 12.3 M supervised windows in total (inferred: 32,000 × 6 × 64).
- Sampling: `uniform_frac 0.25`, `platform_probs null`, `focus_trajs null`; semantics not stated (inferred: a quarter
  of the samples drawn without platform balancing).
- Augmentation keys (semantics inferred from names, no code): time scaling up to 3.0× with probability 0.5
  (`time_scale_max 3.0`, `time_scale_prob 0.5`, `time_scale_body false`); `window_jitter 200` (random sub-window
  phase); accel noise 0.05, gyro noise 0.005, accel bias 0.1, gyro bias 0.01; vibration `vib_max 3.0` with
  `vib_prob 0.3`. Off: spatial scaling (`space_scale_prob 0`), yaw augmentation (`yaw_aug_prob 0`).
- Compute: not stated (an RTX 5080 is named for inference).

## Inference

- `infer.py`, per trajectory: chunks of 64 windows plus 7 context windows each side, indices clamped at the
  trajectory ends (edge replication) with a window mask; cores do not overlap, so each window is predicted once.
  Requires contiguous `win_idx`.
- EMA weights, no ensembling, no TTA (README). TF32 off; a clean run reproduces the submission to 1.3e-6. About 10 s
  for the full test set on an RTX 5080; CPU works.
- **Turn-kinematics speed gate** (`physics_gate.py`), per trajectory, from its own IMU and predictions only:
  window-mean f and ω, 5-window moving average, `ac = sqrt(max(|f|² − g², 0))`, `v̂ = ac/|ω|`; reliable windows have
  |ω| > 0.3 rad/s, ac > 0.5 m/s², |prediction| > 0.5 m/s; at least 6 needed; `r = median(v̂ / |prediction|)`.
  If `r > 1.1` and the mean predicted speed is ≥ 1.5 m/s, the whole trajectory is multiplied by
  `min(1 + 0.5 (r − 1), 1.3)`. Constants fixed before submission. Fires on 9 of 89 test trajectories, all aerial.
- Why the gate is restricted to the fast band: measured median (physics / true speed) is 1.47 below 2 m/s, 1.26 at
  2–5 m/s and 0.95 above 5 m/s; on held-out fast flights the estimator correlates +0.727 with the true speed ratio,
  while the network underestimates a held-out 7.82 m/s flight of a rig seen in training (at 7.81 m/s) by 30 %.

## Data quirks handled

- **Mirrored drone IMU frames** relative to the labels → 5 learned frame adapters (initialised to the mirrors "found
  in the drone audit").
- **World-frame IMU streams** on some drone recordings (README "world-frame-IMU-stream detector") → a supervised
  world-frame logit (training only) and raw-axis vibration features.
- **Speed underestimation on fast racing flights** → the physics gate.
- Trajectory ends: edge-replicated, masked context windows.
- The underlying audit (`TARTAN_STEP1_REPORT.md`) is not in the repo, so these claims cannot be checked here.

## Reported results

| Item | Value | Source |
|---|---|---|
| Official service, all 89 test sequences (v25 = v19 + gate) | **0.25650**: macro ATE20 0.64242, AVE 0.21338, RTE 0.96484 | `README.md` |
| Same weights without the gate (v19) | 0.26105 | `README.md` |
| Gate effect, aerial platform | AVE 0.64768 → 0.63611, ATE20 1.18942 → 1.12112, RTE 3.01999 → 2.81525; car, legged, handheld unchanged to 5 decimals | `README.md` |
| Kaggle private / public | 0.19015 (#17/132) / 0.32922 (#20, best public over 64 submissions) | `data/lb/*.csv` |
| Val, per-platform official numbers, ablations | not stated (in the unreadable report PDF) | — |

- The README score was corrected in `e3efb57`: an earlier version had the ATE20 and RTE columns swapped (0.29790).
- On the same scoring service: Lexxxxx 0.25878, ilytix 0.27522 (sibling files). On Kaggle private ENIO is also the
  best of the three (0.19015 vs 0.19912 vs 0.22676).

## Compared with our model — ideas we do not have yet

Our model: val 0.218 (train only), private 0.237 (train+val). ENIO private 0.19015 is 0.047 better. Without the report
there are no ablations, so the evidence for most items below comes from other teams.

1. **Turn-kinematics speed gate (post-processing).** Evidence: −0.0046 on the official full test (0.26105 → 0.25650),
   all from 9 aerial trajectories; the other platforms do not move. Caveats: the thresholds are calibrated to ENIO's
   network bias; our val has no racing flights, so a local check needs held-out racing training flights
   (`drone_train_0000–0042`, see `docs/discussions/DIGEST.md`). Effort: very low. Copy the ~40 lines of numpy, apply
   them to our test predictions, test with one late submission.
2. **Physically consistent time-scaling augmentation** (ENIO: up to 3×, p 0.5). No ENIO ablation, but strong evidence
   from other teams: Lexxxxx val −0.015, ilytix val −0.013 / public −0.022, Bharath Shankar full test 0.295 → 0.270
   (see `off09-lexxxxx.md`, `off10-ilytix.md`). Effort: medium-low, since our sampler already re-cuts windows with
   exact labels.
3. **Turn-kinematics speed features (9) and multi-band vibration covariance (66) per window into the cross-window
   RNN**, with the vibration block scaled by the model's own drone probability. Evidence: none isolated; the speed
   cue has trajectory-level correlation 0.87 with speed on body-frame drones. Effort: low. These are numpy features
   per second, appended to our 15 strap-down features; the gate reuses our platform head's softmax.
4. **EMA of weights (0.999), submitted as the final weights.** Evidence: none isolated here; ilytix's final EMA was
   within 0.0003–0.0026 of its best epoch, and Lexxxxx measured EMA as null. Effort: trivial.
5. **Sensor noise, bias and vibration augmentation** (accel 0.05 / gyro 0.005 noise, 0.1 / 0.01 bias, vibration ×3,
   p 0.3). Evidence: none here; Lexxxxx found bias perturbation worse and accel-gain scaling +0.0024. Effort: low.
   Low priority.
6. **Sensor-frame velocity auxiliary head and frame adapters for mirrored drone frames.** These mostly matter for an
   equivariant network; ours is unconstrained and can learn fixed per-source frames (inferred). Effort: medium.
   Low priority.
7. **SO(3)-equivariant VN backbone.** No local evidence; Lexxxxx's O(2) EqNIO-style frame was +0.24 worse on val.
   Effort: high. Low priority.

Already equal or better on our side: overlapping inference (ours: stride 16 s with Hann weights; ENIO: non-overlapping
cores with 7-window margins), 64-window context, platform CE (theirs 0.05, ours 0.1), final model trained on
train+val.
