# Official 10. ilytix — Kaggle private 0.22676

Team `ilytix`: Mohosin Mahmud and Mohammed Imamul Hassan Bhuiyan (BUET, Dhaka). Official organizer top-10 #10 per the
brief; the repo says only "the team received the challenge award" (`README.md`). Kaggle private **0.22676, rank
31/132** (README rounds to 0.227; our `data/lb/private.csv` line 31). Public **0.33318** (rank 25, 20 submissions).
Official scoring service, all 89 test sequences: **0.27522**.

**In one line:** a small, deliberately standard 1.38 M-parameter model with a careful one-variable ablation record.
A 4-layer strided CNN encodes each 1-s window of 9 channels (raw IMU + complementary-filter gravity direction). A
continuous 32-d "embodiment" vector, the masked mean of the chunk's window embeddings, applies FiLM after a BiGRU
over ≤ 64-window chunks. The loss is the metric's own AVE term + 0.1 platform CE. The last large gains came from
data: drone-only time scaling that keeps the vibration band and random window-phase jitter.

- **Sources read** (base `external/winners/off10-ilytix/`, https://github.com/mohosin9602/inertialOdometrytartanimuC,
  clone at `a76758b`; the report cites `cc87350`): `README.md`, `mySolution/repro/README.md`,
  `report/technical_report.pdf` (all 8 pages), `mySolution/runs/20260919-m23-phase-trainval-seed42-b8e7089e/config.json`
  (submitted run), `…/env.json`, `…/history.json` (first and last epoch), and the train-only twin
  `mySolution/runs/20260919-m23-phase-seed42-d8c05965/{config,metrics}.json`. The "N chunks, M steps/epoch" lines were
  grepped from `mySolution/notebooks/*.ipynb`. Code in `mySolution/src/`: `models/two_stage.py`, `embodiment.py`,
  `conditioner.py`, `encoder.py` (cnn_small), `context.py` (BiGRU), `heads.py`; `data/timescale.py`, `chunks.py`
  (phase and time-scale path), `sampler.py`; `losses/ave.py`, `compose.py`, `ate20.py` (docstring);
  `prep/orientation.py` (filter and constants), `norm.py`, `features.py`; `post/chain.py`; `predict_test.py`.
- **Not read:** `tests/*`, `src/evaluation/*`, `src/report.py`, `src/bakeoff.py`, `prep/gyro_denoise.py`,
  `prep/segments.py`, the notebooks beyond the grep, `report/per_sequence_ilytix.csv` (its values are in report
  Table V).
- **External links found:** the GitHub repo above, the organizers' starter kit https://github.com/superxslam/TartanIMU
  (commit `52fbc14`, used read-only for the scorer), the HF dataset `Tartan-IMU/IROS-Tartan-IMU-Challenge`. Kaggle
  submission 56355012.

## Input & preprocessing

- **9 channels** (`input_repr: body_grav`): the raw 6 axes at 200 Hz (no resampling, clipping or denoising), plus the
  body-frame gravity direction from a **causal complementary filter** run over the whole trajectory
  (`prep/orientation.py`). Per frame it propagates `g ← g − (ω×g)·dt`, then blends toward a/|a| with gain α = 0.003
  × trust, where trust is a Gaussian bump in `||a| − 9.81|` with tolerance 5 m/s², then renormalises. α was swept over
  0.001–0.1 on 16 val trajectories: 0.003 gives the best macro median tilt error (1.84°); car and dog prefer 0.001,
  drone 0.1. No labels are used.
- Median tilt error of that filter on val: car 0.82°, dog 1.58°, drone 6.57°, human 1.52°. Two-sided estimators
  (forward-backward, 5-s box, RTS) are more accurate in tilt, but RTS-smoothed gravity was worse on val (see results).
- **Normalisation:** fixed per-channel constants computed once over train. Per-trajectory statistics are averaged,
  then averaged over platforms (`prep/norm.py`). Never per-window standardisation, which "deletes exactly" the
  amplitude and frequency cues that identify the platform.
- Gravity stays in the raw accel; gravity is **offered as channels, not imposed as a frame**. The gravity-aligned
  input frame was measured worse.
- No strap-down or gyro-integration features.

## Architecture

`src/models/two_stage.py`, 1,378,279 parameters:

- **Window encoder `cnn_small`** (645 k): 4 × [Conv1d k7 stride 2 → channel LayerNorm → GELU], widths 64/128/192/256
  (200 → 100 → 50 → 25 → 13), mean over time, Linear → 256-d, dropout 0.1. LayerNorm only; BatchNorm is avoided
  because batches hold consecutive, near-identical windows.
- **Embodiment branch** (37 k): masked mean of the chunk's window embeddings → MLP 256→128→32 → LayerNorm → continuous
  vector e ∈ R³² per chunk. The training-only platform head Linear(32→4) reads e; nothing on the velocity path reads
  its output (`tests/test_m5.py` checks that deleting it changes no prediction).
- **Trajectory context** (659 k): 2-layer bidirectional GRU, 128 units per direction, packed to the valid length →
  Linear 256 → residual add → LayerNorm. Each window sees up to 63 windows on each side.
- **FiLM** (35 k): MLP(32→64→512), zero-initialised → γ, β; `h ← h⊙(1+γ) + β` on the GRU output.
  **Velocity head** (1.3 k): LayerNorm + Linear(256→3).
- Chunks of at most 64 windows that never cross a trajectory boundary; padded only within a length bucket, masked
  everywhere.
- No MoE and no routing. The `moe` conditioner mode raises `NotImplementedError`; its docstring warns that a soft
  gate can collapse onto one expert while the loss looks healthy (`models/conditioner.py`).

## Targets & losses

- Per-window mean body-frame velocity, one output per window. Under time scaling and phase jitter the labels are
  recomputed as window means of the per-frame truth.
- **L = 0.8156 · mean‖v̂ − v‖₂ + 0.1 · CE_platform** (`config.json` `loss.terms`). 0.8156 = 0.6/0.7356, so the
  velocity term reads directly in score points. Mean of Euclidean norms over real windows, not MSE.
- **ATE20 term built and switched off:** an exact differentiable port of the scorer's `_ate_segment` (matches it to
  4.6e-15; Umeyama alignment detached, since by the envelope theorem its gradient is zero and SVD gradients NaN on
  zero predictions), at metric weight 0.1284. Result: ATE20 −2.7 % but AVE +6.6 %, net val +0.0087.
- No dense targets, no drift loss.

## Training

- **Submitted run** `20260919-m23-phase-trainval-seed42-b8e7089e`: train + val (all 475 labelled trajectories),
  nothing held out, the final **EMA (0.999)** weights after the last epoch, no checkpoint selection. During
  development, 61 training trajectories were sealed as a holdout and val was the primary selection signal.
- **Sampler `platform_balanced`:** every batch holds 4 chunks, one per platform; chunks are uniform within a
  platform (no per-trajectory weighting). An epoch is a fixed number of balanced steps set by the largest platform:
  1,804 chunks, 596 steps/epoch for train+val (1,403 / 470 train-only). 150 epochs ≈ 89 k steps (inferred).
- Training chunks: `chunk_len 64`, `chunk_stride 64` (non-overlapping; phase jitter moves the grid).
- AdamW lr 3e-4, weight decay 0.01, 5 % linear warm-up then cosine to zero, grad clip 1.0, dropout 0.1, fp32, seed 42.
  86 min on one free Kaggle T4 (34 s/epoch). Final-epoch training AVE 0.077 (`history.json`).
- **Augmentation 1: drone time scaling** (`data/timescale.py`, recipe `timescale_drone`), p 0.5 on drone chunks,
  speed s log-uniform in [1.0, 1.4] (√1.87 = 1.37 moves the training drones' median acceleration onto the test
  drones'):
  - Gravity is split off with an IMU-only two-sided 5-s box estimate, not the GT attitude.
  - Linear acceleration below 8 Hz is time-compressed and scaled by s²; gyro below 8 Hz by s.
  - Content above 8 Hz is copied at native speed from the original stretch the window came from, so motor tones keep
    their frequency.
  - Gravity channels are re-estimated on the new signal by the run's own filter.
  - Labels: per-frame velocity × s, window means recomputed.
  - Exact to 0.03–0.06 m/s² on noise-free synthetic IMU.
  - Drone only "because it was measured": test drones show 1.87× the training drones' low-frequency acceleration, and
    a sped-up dog "does not exist" (fixed gait rhythm).
- **Augmentation 2: window-phase jitter**, all platforms, every chunk (p 1.0): the window grid is shifted by 1–199
  frames and the labels are recomputed from per-frame truth.
- Rejected augmentations: re-mounting rotations, time scaling for car/dog/human, mirroring, magnitude scaling, time
  reversal.

## Inference

- Per test trajectory (`predict_test.py` → `pipeline.predict_dataset`): filter → normalise → **non-overlapping** chunks
  of ≤ 64 windows (514 chunks; the shortest test trajectory, 14 windows, is one chunk) → one forward pass per chunk.
  Each window is predicted exactly once, from the EMA weights.
- No TTA, ensembling, smoothing or rescaling. 740 windows/s on one CPU thread, under 0.5 GB RAM.
- **Not submitted:** 50 % chunk overlap with averaging, val −0.0029 (0.2248 → 0.2221). Edge windows of a chunk are
  18 % (car) to 33 % (human) worse than interior ones.
- `post/chain.py` has two ops, off and measured near-worthless: zero-velocity clamping (even a perfect oracle is
  worth ≤ 0.0058, negative above 0.10 m/s) and a scalar gain (optimum g = 1.025 worth 0.00024; every g < 1 is worse).

## Data quirks handled

- **Starter kit and scorer** (`mySolution/repro/README.md`): four defects stop the kit from running as shipped. The
  scorer conventions were pinned with GT: position at the window end, attitude at the window middle → val GT floor
  ATE20 0.0997 m (score 0.0128); all-zeros on val 1.0144. The published baseline routes by the true platform
  (val 0.4185); legal forced-head use gives 0.8346.
- **Short trajectories:** 72.6 % of train+val trajectories are shorter than 64 windows (all drone, 16 % of dog), so
  embodiment means, GRU packing and the AVE denominator all count real windows only.
- **Platform imbalance:** uniform-by-window sampling would give drone 17.4 % of the loss, uniform-by-trajectory 73.2 %;
  hence platform-balanced batches.
- **Observed but not corrected in the model:** the gyro y and z axes are flipped relative to the accelerometer on 24
  of 48 val drone flights (the two frames agree on only 9); the drone accelerometer frame is yawed 0/−90/180/90° from
  the velocity frame per flight; 5 labelled trajectories have corrupt GT attitude (`dog_val_0010` 66° off). Fixing the
  gravity-filter frame with GT changed drone AVE by only +0.003 m/s.
- Test drones are more dynamic than training drones (1.87× low-frequency acceleration, label-free), which motivated
  drone-only time scaling.

## Reported results

- **Official service, 89 sequences:** 0.27522; macro ATE20 0.6791, AVE 0.2306, RTE 1.0313. Per platform
  (ATE20/AVE/RTE): car 0.3906/0.0767/0.2986, human 0.6771/0.0638/0.3486, dog 0.3863/0.0825/0.3694,
  drone 1.2625/0.6992/3.1084. Drone is 66.5 % of the score. The five worst sequences (IDs 29, 56, 30, 38, 37; 17–42
  windows) hold 39 % of summed AVE; the Spearman correlation of sequence length with AVE is −0.74.
- **Kaggle:** public 0.33318, private 0.22676.
- **Val, train-only twin** (`d8c05965/metrics.json`): 0.2248; macro AVE 0.1735, ATE20 0.6488. ATE20/AVE: car
  0.600/0.131, dog 0.484/0.098, drone 0.917/0.382, human 0.595/0.083.
- **Ablation ladder** (report Table VI; val = official code on val; the top block is train minus the sealed holdout,
  mean ± sd over 3 seeds; the bottom block adds one change per row on all of train, seed 42):

| Configuration | Val | Drone AVE | Public LB |
|---|---|---|---|
| Baseline, `--head human` (legal) | 0.8346 | – | – |
| Baseline routed by true label (illegal) | 0.4185 | – | – |
| One net + embodiment, 1 window | 0.3663 ± 0.0018 | 0.720 | – |
| + BiGRU context (64-window chunks) | 0.2646 ± 0.0016 | 0.461 | – |
| + FiLM instead of concat | 0.2542 ± 0.0016 | 0.435 | – |
| − gravity channels (6 ch.) | 0.2721 ± 0.0040 | 0.436 | – |
| FiLM model, 6 ch. (no gravity) | 0.2476 | 0.404 | 0.45617 |
| FiLM model, 9 ch. | 0.2421 | 0.427 | 0.39119 |
| + drone time scaling | 0.2288 | 0.376 | 0.36871 |
| + window-phase jitter | 0.2248 | 0.382 | 0.33971 |
| + train on train+val (submitted) | n/a | n/a | **0.33318** |
| (50 % chunk overlap, not submitted) | 0.2221 | 0.382 | – |

- **Rejected one-variable changes** (Table VII, Δval / ΔLB, positive = worse): exact ATE20 loss +0.0087 / –;
  auxiliary gravity-regression head (3 seeds) −0.0008 / –; gravity-aligned input frame +0.0104 / +0.0431 (in the
  6-channel model it changed AVE by human −0.019, car −0.007, drone +0.161); AirIO-style attitude branch +0.0166 / +0.0800; RTS-smoothed two-sided gravity
  +0.0127 / −0.0172; re-mounting rotation augmentation +0.0882 / +0.1197; TCN encoder +0.0181 / +0.0583; ResNet-1D
  4.71 M params +0.0017 / +0.0198; time scaling on all platforms −0.0043 / +0.0183; causal (past-only) context
  +0.0384 / +0.0889 (drone carries 82 % of that cost).
- **Seed noise:** 2σ = 0.0037 for 3-seed means, about 0.009 for single seeds. Training AVE is 1.6–3.9× below val
  (over-fitting, largest on drone).
- Other findings: on val, drone error is 63 % direction error (median angle 14.7°); a perfect-direction oracle would be
  worth 0.0535. The optimal gain for windows > 90° off is 0, because shrinking toward zero is the right hedge under a
  mean-of-norms metric. Adding val to training was worth 0.020 on public in one recipe and 0.007 in another.
  "Val mis-ranked the LB several times": changes that add distinct samples (phase jitter, time scaling, more data)
  helped the public LB even when val was flat; changes that add capacity or constraints hurt it.

## Compared with our model — ideas we do not have yet

Head-to-head: our val 0.218 beats their train-only twin's 0.2248, and we are better on car AVE (0.114 vs 0.131).
Yet their train-only public was 0.33971 against our 0.37767, and their train+val private 0.22676 against our 0.237.
Their test advantage likely comes from changes that val barely rewards (inferred): gravity channels (val −0.006,
public −0.065) and drone time scaling (val −0.013, public −0.022). Their val drone AVE (0.382) roughly equals ours
(0.388).

1. **Per-frame gravity-direction channels from a complementary filter** (+3 CNN input channels; α 0.003 with a
   Gaussian trust on `||a| − g|`). Evidence: public −0.065, the largest public gain in their table; val −0.0055
   (single seed), and removing them costs +0.0179 in the 3-seed block. Keep it as channels: rotating into the
   gravity frame was +0.0104 val / +0.043 public. Our strap-down features only see gravity from the 64-s chunk mean.
   Effort: low (filter once per recording, cache, 6 → 9 channels). Lexxxxx's 8-channel decomposition variant is the
   alternative (`off09-lexxxxx.md`).
2. **Drone-only time scaling that keeps the > 8 Hz vibration at native speed** (s log-uniform in [1, 1.4], p 0.5,
   gravity channels re-estimated on the new signal). Evidence: val −0.0133, public −0.0225. Applied to all platforms
   it was worse on public (+0.018). Their version needs no GT attitude for the gravity split (5-s box estimate).
   Effort: medium-low, on top of our existing exact-label re-cutting.
3. **FiLM from a chunk-level embodiment vector**: masked chunk mean of window features → MLP → 32-d → zero-initialised
   FiLM on the GRU output, with the platform CE on that vector. Evidence: FiLM vs concatenation −0.0104 val (3 seeds).
   Our platform head is only an auxiliary loss and nothing conditions on it (inferred from our model description).
   Effort: low-medium.
4. **EMA of weights (0.999), submitted as the final weights.** Evidence: weak. The final EMA was within 0.0003–0.0026
   of the best epoch over seven runs, which is not an ablation against no EMA. Effort: trivial.

Things we already have, and their numbers confirm them: random window-phase shifts (val −0.004, public −0.029),
overlapping-chunk inference (val −0.0029, which they did not submit), platform-balanced sampling (we additionally
sample trajectories uniformly), the metric's mean-norm loss, and a train+val final model.

Their negatives that inform our choices: exact ATE20 loss hurts; rotation augmentation hurts badly; a 3.4× larger
encoder ties on val and loses on public (cf. our null GRU-256 run); causal context costs about 0.04 val; an output
gain or zero clamp is worthless.
