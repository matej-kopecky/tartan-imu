# 2. Team - SPARO — private 0.14733

Kaggle: private **0.14733** (rank 2), best public 0.22736 (rank 3), 142 submissions (`data/lb/`). The published `submission.csv` is "the exact file that produced 0.23110" on public
(`README.md:6, 27`). Whether that file is also the one scored 0.14733 on private is not stated. Members:
`hogyun2`, `jivvon1`, `leejungu`, `seungheeyun`, `smallboyygm` (Inha Univ. per `docs/winners/README.md`).
Official top 10 of 2026-09-27: 2nd.

**One-line summary.** A per-second window encoder (stride-2 conv stem, then bidirectional S4D state-space blocks,
then mean+max readout, plus a window-statistics token) feeds one GRU pass over the whole trajectory. The head is
conditioned on a sequence-pooled, label-free platform posterior: FiLM on the window features, embedding concat,
and a per-platform per-axis output scale. A final rule shortens predicted velocities below 0.5 m/s by up to 3 %.
No TTA, no ensemble, no checkpoint averaging.

- **Sources read** (all under `external/winners/02-sparo/`, read in full):
  - `README.md`, `code/requirements.txt`, `code/predict.py`.
  - `code/imu_challenge/`: `config.py`, `model.py`, `encoders.py`, `ssm.py`, `selective_mamba.py`,
    `strapdown.py`, `raw_context.py`, `hyperadapter.py`, `kinematics.py`, `checkpoint_io.py`, `__init__.py`.
  - `code/tartanimu_challenge/`: `data.py`, `paths.py`, `scoring.py`, `solution.py`, `submission.py`.
  - `submission.csv` (30,644 rows). `ckpt/model.pt` is an LFS pointer (21,724,791 bytes, not downloaded).
- **External links:** HF repo https://huggingface.co/jivvon2/tartanimu-sparo. Single commit by Jiwon Choi,
  2026-09-21 05:09 UTC, about 5 h after the weights deadline; forum comment in thread 739576. No GitHub repo,
  no report and no slides found locally.
- **Missing from the repo:** the README layout lists `code/evaluate.py`, `code/train.py` and `code/configs/`
  (`README.md:65-68`), and `imu_challenge/__init__.py:15` imports a `losses` module. None of these are in the
  repo. So the **submitted config, loss weights and training recipe are not stated**.
- **What `predict.py` + `requirements.txt` do pin down for the submitted model:**
  - `head.mode == "embodiment"` (`predict.py:61-63`).
  - Recurrent `gru` or `lstm` sequence encoder (`predict.py:64-65`); `requirements.txt:13-16` says
    `window_encoder=motion_ssm` with `sequence_encoder=gru`.
  - FiLM, concat and per-platform output scale (`README.md:50-53`).
  - The code comments carry many dated experiment results. They are quoted below as evidence. Whether each
    option was on in the final model is unknown.

## Input & preprocessing

- 200 Hz, 200-sample windows, 6 channels in the raw order (`data.py:27-37`, `config.py:209-217`).
- **Normalization:** `(imu − input_mean) / input_std` with per-channel buffers stored in the checkpoint
  (`model.py:332-333, 406-413`). The values are not in the repo; the config default is `input_normalization:
  "none"` (`config.py:218`).
- **Gravity:** kept in the signal at inference (inferred).
  - `gravity_canonical` is an option: a per-window shortest-arc roll/pitch onto +z, no yaw (`model.py:18-59`).
  - It is applied only in `forward()` (`model.py:705-721`), and `predict.py` calls `encode_windows` +
    `decode_embodiment_features` directly (`predict.py:78-88`). So it is not applied in the submitted pipeline.
  - The same holds for the raw ±1-window context adapter (`raw_context.py`, used only in
    `_forward_in_input_frame`, `model.py:611-623`), for the in-graph strap-down head (needs `raw_imu`, which
    `predict.py` does not pass; `model.py:529-532`) and for `oracle_attitude` (needs GT attitude). All four are
    therefore inactive at inference and most likely off in the final model (inferred).
- **Derived features:** `motion_statistics`, i.e. per-channel mean, std and RMS of the window (18 values, or 30
  with signed half-window deltas and derivative means). An MLP maps them to the encoder width and adds them to
  the waveform features (`encoders.py:36-49, 215-222, 273-276`).
- **Options, use unknown:**
  - rotor-vibration descriptors (30–80 Hz band share, spectral centroid, diff-std; `encoders.py:13-33`,
    zero-initialized branch);
  - gyro-preintegrated accel (only valid for `motion_tartan_full`, so not in the submitted `motion_ssm` model;
    `encoders.py:500-501`).

## Architecture

- **Window encoder `motion_ssm`** (`FullMotionSSMWindowEncoder`, `encoders.py:183-276`):
  - Stem: Conv1d 6 → C (k7, stride 2) → BN → ReLU → ResBlock(C,C) → ResBlock(C,2C). That gives 100 steps × 2C.
  - Then N bidirectional **S4D** blocks (`ssm.py:46-88`): diagonal state-space kernel with complex state size S,
    FFT convolution with both directions summed, gated GELU output, residual.
  - LayerNorm → readout `[mean, max]` over time → Linear 4C → trunk → LN → GELU → Dropout → Linear → D.
  - Plus the motion-statistics MLP.
  - Defaults: C 64, S 64, N 4, trunk 256, D 128, dropout 0.1 (`config.py:10-41`). Submitted values: not stated.
- **Optional `window_sub_tokens`:** emits K tokens per window, each slice pooled separately, so the sequence
  model sees intra-second order (`encoders.py:256-269`; motivation in `config.py:33-41`). Measured −0.0088
  (`selective_mamba.py:105-108`). `predict.py:84-86` handles K > 1. Whether K > 1 in the final model: not
  stated.
- **Temporal context:** a recurrent sequence encoder over windows (`encoders.py:431-450`). GRU per
  `requirements.txt`. Defaults: hidden 128, 2 layers, dropout 0.1 (`config.py:44-57`).
  - Comments call it "BiGRU" (`raw_context.py:5`, `encoders.py:524-525`) and "the encoder is bidirectional"
    (`model.py:617`), so it is bidirectional (inferred).
  - Training crops are 64 windows (`config.py:123-124`, `encoders.py:245-246`).
  - **At inference: one pass over the whole trajectory**, all windows of a trajectory as one sequence, no
    chunking and no overlap (`predict.py:79-88`).
- **Platform handling = "embodiment" head** (`model.py:284-319, 472-574`). All of it is soft, label-free and
  internal (`README.md:50-53`):
  - Per-window embodiment logits from the window features, MLP D → 128 → 4. They are **mean-pooled over the
    whole sequence** and softmaxed into one posterior per trajectory.
  - Posterior @ embedding table (4 × 64) gives a mixture embedding.
  - (a) **FiLM** on the window features before the GRU, `z·(1+γ)+β`, with a zero-initialized last layer.
  - (b) The embedding is concatenated to the GRU output.
  - (c) The velocity is multiplied by **posterior @ `embodiment_scale`**, a learnable 4 × 3 per-platform,
    per-axis scale initialized to 1 (`config.py:91-96`, `model.py:555-558`).
  - Velocity head: MLP (D_seq + 64) → hidden 128 → 3, or optionally a binned head (per-axis softmax over bins
    in ±12, expectation; `model.py:120-140`).
- **Options present, use in the final model unknown:**
  - platform-conditioned residual GRU blocks (`model.py:228-256, 498-509`);
  - "motion-regime hyperadapter", a softmax over 4 low-rank residual bases routed on sequence-pooled features
    (`hyperadapter.py`);
  - direction/speed auxiliary heads; the kinematic auxiliary head (training-only);
  - TTT adapter (`model.py:188-210, 430-433`).
- **Parameter count:** not stated. The checkpoint is 21.7 MB, i.e. at most about 5.4 M fp32 parameters if it
  holds only weights + config (inferred). The default config computes to about 1.3 M (inferred), so the
  submitted model is likely wider or deeper than the defaults (inferred).

## Targets & losses

- **Target:** per-window mean body-frame velocity. `data.py:8-11` notes "a label exists at any offset" and
  `trajectory_windows` takes any stride. So training likely re-cut windows at shifted phases, like our
  phase-shift augmentation (inferred).
- **Loss module is not in the repo**, so the submitted terms and weights are not stated. `LossConfig`
  (`config.py:99-159`) lists the available terms:
  - `ave_weight` 1.0 (default), Huber (δ 0.1), bias, displacement, MoE balance, consistency;
  - `platform_macro` (default True); `sequence_macro`, which weights each sequence equally because drone
    sequences average about 28 windows after short-crop vs 64 for others, so "drone carries roughly 12.7 % of
    the gradient while carrying 51.5 % of the score" (`config.py:110-115`);
  - embodiment CE; drift over spans of 4/8/16/32 windows;
  - **`drift_metric_aligned`**: an ATE20-faithful drift surrogate. It picks the span per sequence from the GT
    distance (20 m, which is 12.0 windows for drone but 65.3 for human), optionally cut at true cumulative
    distance, and "quotients out" the rigid part of the error (`config.py:119-131`);
  - direction/speed; masked reconstruction and future-latent (self-supervised); dense velocity (10 sub-bins);
    delta velocity; relative rotation; kinematic consistency (`kinematics.py`); velocity-bin KL;
  - **CORAL** feature alignment against unlabelled test windows (`config.py:143-151`);
  - **distillation** from an ensemble evaluated on unlabelled test windows (`config.py:152-159`).
- **Aimed at ATE20:** the drift and `drift_metric_aligned` options above. Whether they were used: not stated.

## Training

- **Batch:** "the recipe's real batch of 16" sequences × 64 windows. Gradient checkpointing exists to keep
  BatchNorm statistics at 16 × 64 = 1,024 windows on a 7.65 GiB card (`config.py:28-31`,
  `encoders.py:242-252`).
- **Sampling / cropping:** short-crop (drone ≈ 28 windows vs 64 for others, `config.py:112-113`). Details not
  stated.
- **Train vs train+val:** "full-475" runs existed (475 = 395 train + 80 val, `encoders.py:247`). For the final
  checkpoint: not stated. The speed-rule constants were chosen on val (`README.md:57-58`).
- **Unknowns:** optimizer, LR schedule, epochs, seeds, augmentations: not stated. Resume checkpoints store
  optimizer, scheduler, AMP scaler, epoch/epochs, grad_accum, best, history and RNG states
  (`checkpoint_io.py:173-180`), so AMP and gradient accumulation were used at least sometimes (inferred).
  `head.teacher_epochs` (`config.py:73`) and the `embodiment_posterior` override in
  `decode_embodiment_features` suggest early epochs fed the true platform posterior (inferred).
- **Warm starts:** supported via a pinned "public legacy" checkpoint hash (`checkpoint_io.py:17-19, 119-128`).
  What it is: not stated. The README says "No external or pretrained weights. Training used only the challenge
  data." (`README.md:56`).
- **Compute:** final environment Python 3.12.13, CUDA 13.0, one A100 (`requirements.txt:2-3`). Training time:
  not stated.

## Inference

- One forward pass per trajectory (`predict.py:78-88`):
  - windows encoded in chunks of 256, fp16 autocast on CUDA;
  - then `decode_embodiment_features` over the full window sequence.
  - 0.36 GiB VRAM, under 1 min on an A100; also runs on CPU (`README.md:22-25`).
- **No TTA, no overlap, no ensemble, no checkpoint averaging/EMA/SWA** (`README.md:54-55`, `predict.py:11-13`).
- **Post-processing, one global rule:** `v ← v·(1 − 0.03·(1 − min(|v|/0.5, 1)))`. At most 3 % shrink at 0
  m/s, none at ≥ 0.5 m/s (`predict.py:39-43, 90-101`; `README.md:36-44`).
  - Rationale: below 0.5 m/s the direction is nearly unknowable and "the AVE minimiser is v·cos θ, i.e. shorter
    than the truth" (`predict.py:91-95`).
  - Constants chosen on val. The gain is not stated.
- If the submitted model had a TTT adapter, it is applied inside `encode_windows` (`model.py:430-433`). Whether
  it was adapted on test IMU: not stated.

## Data quirks handled

- **World-frame drone IMUs:** "Measured over all 289 training drone trajectories: 245 of them carry an IMU that
  is already expressed in a world-like frame (its gyro tracks world angular rate with y and z flipped) while 44
  carry a genuine body-frame IMU" (`strapdown.py:14-24`).
  - Their in-graph strap-down head learns a per-segment `gyro_scale` switch (→ 0 freezes the frame, → 1 is a
    true strap-down) and a per-segment gate (`strapdown.py:108-182`).
  - This branch is inactive in `predict.py` (inferred not used in the final model).
  - Same finding as Marco's 284/337 split (which counted train+val).
- **Train-vs-test shift:** a train-vs-test discriminator on raw window statistics reaches AUC 0.686 pooled and
  0.911 for drone (`config.py:143-148`). This motivated the CORAL option.
- **Drone sequences are short:** about 28 vs 64 windows. Handled by the `sequence_macro` loss option.
- **Solution convention for local scoring:** position at the window end, orientation at the window centre
  (`solution.py:46-47`). Same as our calibrated convention.
- **Not stated:** two-IMU racing flights, IMU↔GT time offsets, the fast test flights.

## Reported results

- **Kaggle:** private 0.14733 (rank 2), best public 0.22736. Published CSV: public 0.23110.
- **Val numbers in code comments** (official scorer with test-set constants, so comparable to our val
  numbers; inferred). The dates and configs behind them are not stated:
  - Four separately trained models: 0.2028–0.2068 each; **their mean prediction 0.1938** (`config.py:155-157`).
    This was the motivation for the distillation option.
  - Sub-window tokens: **−0.0088** (`selective_mamba.py:105-108`).
  - EqNIO-style canonicalization (gravity alignment + learned yaw): **0.4254**, "the worst result in the
    project", blamed on yaw jitter (`model.py:29-35`).
  - Training with batch 4 × 64 instead of 16 × 64 (BatchNorm statistics) on full-475: **0.0101 worse on the
    leaderboard** (`encoders.py:243-248`).
  - Windows the encoder maps close together still differ by 0.795 m/s in drone velocity, "and the model still
    reaches 0.331" (`config.py:33-37`). Probably drone AVE on val (inferred).
  - An offline strap-down smoother fitted to the network's predictions "lowered drone AVE by 31 % on held-out
    real drones" (`strapdown.py:9-11`).
  - The strap-down parameterization fitted to GT reaches AVE 0.145 on body-frame drones, where the network has
    0.576, but 1.384 on world-frame drones, where the network has 0.246 (`strapdown.py:168-172`).
  - Twelve window backbones were swept at matched capacity (`raw_context.py:7-8`). Per-backbone numbers are not
    stated.
- **Per-platform AVE/ATE20 for the submitted model:** not stated.
- **Gap to our val:** their single-model val 0.203–0.207 is only 0.011–0.015 below our 0.218, yet private is
  0.147 vs our 0.237. The repo does not explain the gap (inferred). Candidates: a larger final model,
  train+val training, sub-tokens, or the test-transductive options (CORAL, distillation on test windows, TTT).
  Which of these were used is unknown.

## Compared with our model — ideas we do not have yet

Ranked by likely impact for us. Our model, for reference: per-second ResNet CNN + 2-layer BiGRU over 64 s
chunks with Hann overlap, a 0.1 platform CE only, no conditioning.

1. **Embodiment-conditioned decoding.**
   - *What:* pool per-window platform logits over the whole sequence into one posterior. Use it for FiLM on the
     window features, an embedding concatenated to the GRU output, and a learnable 4 × 3 per-platform,
     per-axis output scale. We only train a CE head and never feed it back.
   - *Evidence:* no ablation in the repo. README presents it as the core of the head.
   - *Effort:* low (about 40 lines; the zero-initialized FiLM starts as identity).
   - *Compliance:* host-allowed internal conditioning (739576 §3).
2. **Whole-trajectory recurrent pass at inference.**
   - *What:* trained on 64-window crops, applied to the full trajectory in one pass.
   - *Evidence:* no ablation.
   - *Effort:* trivial for our BiGRU. Compare on val against 64 s / stride-16 Hann chunks. Risk: length
     extrapolation of the GRU.
3. **Sequence-equal loss weighting** (`sequence_macro`).
   - *What:* average the loss per sequence, then over sequences, instead of per window, so short drone crops get
     their score share.
   - *Evidence:* argument only (drone 12.7 % of gradient vs 51.5 % of score). Use in the final model unknown.
   - *Effort:* trivial. Check whether our batches pad short drone trajectories, which would under-weight them
     the same way.
4. **Sub-window tokens into the sequence model.**
   - *What:* K slices per second pooled separately, so the GRU sees intra-second order.
   - *Evidence:* −0.0088 val.
   - *Effort:* low-medium. Our encoder already has 10 sub-steps for the dense head, so we can feed K = 2–5
     tokens per second and fold them back with a mean or a linear map.
5. **Window encoder: S4D blocks + motion-statistics token.**
   - *What:* bidirectional S4D over the 100-step stem output, `[mean, max]` readout, plus an MLP on
     mean/std/RMS per channel.
   - *Evidence:* chosen from a 12-backbone sweep; no numbers given.
   - *Effort:* adding the statistics token is trivial. S4D (`ssm.py`, 88 lines) is medium.
6. **Low-speed shrink rule.**
   - *What:* `v·(1 − 0.03·(1 − min(|v|/0.5, 1)))`.
   - *Evidence:* gain not stated.
   - *Effort:* trivial; tune b and s0 on val together with a global/speed-dependent stretch (URAD × 1.02,
     Marco's gain).
7. **Distill an ensemble into one network.**
   - *What:* the 4-model mean scored 0.1938 vs 0.2028–0.2068 single.
   - *Effort:* medium (train several seeds, then a student on their averaged predictions).
   - *Compliance:* the student is one weight set, but host ruled "second-stage learners case by case"
     (742864 §2), and distilling on test IMU must be declared (742864 §1). Safer: distil on train/val windows
     only.
8. **ATE20-faithful drift loss.**
   - *What:* segments of 20 m of GT path, not fixed windows. Remove the rigid (SE(3)) part before penalising.
   - *Evidence:* not stated. Our naive drift loss (0.2, 0.05) did not help, and this variant targets exactly
     what ATE20 measures.
   - *Effort:* medium.
9. **Physics evidence that points to Marco's approach.**
   - *What:* an offline strap-down smoother on network outputs gave −31 % drone AVE on held-out body-frame
     drones. 245/289 training drones have world-frame IMUs, for which a body-frame strap-down is wrong.
   - *Effort:* see `01-marco.md` items 1-2.
10. **Keep BatchNorm batches large.**
    - *What:* 16 × 64 windows vs 4 × 64 cost 0.0101 on the leaderboard. We already use 16 chunks × 64 s.
    - *Effort:* none unless we shrink batches. Matters if we scale the model and run out of memory; use gradient
      checkpointing rather than smaller batches.
11. **Transductive options** (CORAL against test windows, TTT adapter).
    - *Evidence:* motivated by drone train/test AUC 0.911. Use and gain not stated.
    - *Effort:* medium. Allowed if declared (742864 §1). Low priority until 1-4 are tried.
