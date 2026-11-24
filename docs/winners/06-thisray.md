# 6. thisray — private 0.15769

Team `thisray`: Ssu-Rui Lee, RaydioTek, Taiwan. Kaggle private #6 (0.15769), official organizer top-10 #7
(`docs/winners/README.md`), public LB #1 at 0.20074. **That public score is not from either final.** Per their own
disclosure it comes from an abandoned leaderboard-probing branch that was not selected (see "Reported results").
Most of the work was done by AI agents (Claude Opus 5 / 5.5, Fable 5.1, Codex `gpt-5.6-sol`) directed by the author
(`report_thisray.md:307-317`).

**In one line:** a 43.7 M-parameter neural "prior" (per-window transformer encoder, 8 parallel bi-GRUs over 64-window
context, stride-1 multi-view median TTA, weight soup), then a **physics post-processing chain**. The chain is a shared
267-parameter readout that mixes the prior with strapdown least-squares projections, followed by rule-gated
parameter-free solvers: rotor-drag smoother for racing drones, world-frame fits for drone-B, segmented
strapdown + ZUPT for dog/car/human. The physics chain is worth −0.084 of the score on the full test set.

- **Sources read:** `README.md` (all 905 lines), `report_thisray.md` (team report, full), `df1_branch8_h64_trainval50_gb10_s17.yaml`
  (base fine-tune config), `pipeline*.json`, `world_g2_config.json`, `weights/manifest_S-C3.json`, `SOURCES.md` (head),
  `inference.py`, `tartanimu_release/{network_prior,physics,detectors,world_g2,fast_window_gain}.py`;
  `vendor/src/tartanimu/models/{full_exposure_body,query_context,exact_mean_readout}.py`, `exact_mean_physics.py`,
  `bodylf_operator.py`, `advanced_runner.py` (forward, loader, train setup), `query_context_data.py`, `torch_bridge.py`
  (chunk/phase dataset), `data.py` (`window_at`), `sampling.py`, `training.py` + `losses.py` (loss terms), `runner.py`
  (scheduler, clipping), `body_tilt.py`, `augment.py` (bias, degradation notes), `fable_dynsynth.py` (frame-law notes),
  `features/physics.py` (docstrings); `vendor/scripts/replay_frozen_{body_v4b,world_w1,dog_v3}_20260912.py`,
  `vendor/scripts/r15/l1_pareto/core.py` (`solve_hybrid`), `r15/l1w_world/world_core.py`, `r15/l2w_world/spectral.py`,
  `r15/l2b_ground/{phase_c,g4_hyb_copy}.py`, `vendor/l16/{att16,g2_stage}.py`; module docstrings of every other
  vendored file. Our `data/lb/private.csv` and the public LB CSV for the scores.
- **Not available:** `tartanimu-technical-report-thisray.pdf` is a git-lfs pointer (131 bytes), so the IEEE report
  (appendices B and F, per-sequence tables, failure-mode analysis) could not be read. Weights are LFS pointers too.
  **Training code is not released** ("retained in the private research repository", `report_thisray.md:34`).
  Only the base fine-tune config ships. The vendored `src/` contains the model, loader, loss and augmentation code
  the trainer imports, so the training recipe can be reconstructed from config + code, but the warm start's own
  recipe is not stated.
- **Links:** HF repo https://huggingface.co/gn01697933/tartanimu-iros2026-unified-model (the clone's `origin`).
  Official scoring Space https://huggingface.co/spaces/Tartan-IMU/imu_odometry_challenge_scoring, which they used on
  all 89 test trajectories (we must not; see "Compared with our model"). No GitHub link or Kaggle writeup found.

## Input & preprocessing

- Raw 6-axis IMU at 200 Hz, 1 window = 200 samples. **No resampling, gravity alignment, orientation
  canonicalisation or filtering** of the network input (`report_thisray.md:105-107`).
- Fixed scaling, no dataset statistics: `acc / 9.81`, `gyro / π` (`full_exposure_body.py:304-305`). Gravity stays
  in the signal.
- Extra per-window inputs inside the encoder:
  - a 2-channel phase code (`linspace(-1,1)` and `sin(π·linspace)`) through its own conv stem, added to the
    accel/gyro tokens (`full_exposure_body.py:306-312`);
  - the unit direction of the 1-s mean specific force, through `Linear(3,384)+tanh`, added to the pooled embedding
    (`full_exposure_body.py:107, 325-326`).
- **No physics/strapdown features in the deployed network.** `physics_channels: false`, and gravity horizons, exact-mean
  tokens and contract hypotheses are all off (config `model:`; `query_context.py:97-102` forbids them with H64
  context). All strapdown physics happens **after** the network, in numpy (see "Inference").
- Each window is encoded independently (`encode_context` reshapes to `[-1,1,200,6]`, `query_context.py:295-306`).
  Cross-window information comes only from the GRUs.

## Architecture

`FullExposureQueryContext` (`query_context.py:24`, base class `FullExposureBodyE2E` in `full_exposure_body.py:25`).
**43,669,432 parameters, 266 tensors.**

- **Window encoder:**
  - stems: accel `Conv1d(3,192,k9,s4)` and gyro `Conv1d(3,192,k9,s4)`, concatenated, plus the phase stem
    `Conv1d(2,384,k9,s4)`;
  - temporal mixer: depthwise `Conv1d(384,k7,s2)`, GroupNorm(12), SiLU, 1×1 to 768, GLU, 1×1. This gives
    **25 tokens × 384**;
  - learned position embedding, then a **4-layer pre-norm Transformer encoder** (d=384, 8 heads, FF 768,
    dropout 0.1, GELU);
  - mean-pool the tokens and add the gravity projection, giving a 384-d embedding per window
    (`full_exposure_body.py:61-106, 289-336`).
- **Temporal context:**
  - **8 parallel 2-layer bidirectional GRUs** (hidden 384, dropout 0.1), all reading the same window embeddings
    (`full_exposure_body.py:190-222`);
  - each runs over a **64-window context** (24-window halo on each side of a 16-window query block, clipped at
    trajectory ends; `query_context_data.py:96-117`);
  - each GRU's states at the 16 query positions go to its own head `LN → Linear(768,384) → SiLU → Linear(384,3)`;
  - velocity = **mean of the 8 branch outputs** (`query_context.py:486-507`).
- **Low-frequency residual:** from the main GRU's context mean-pooled over the 16 query windows, `dct_head` predicts
  24 = 8 DCT-II coefficients × 3 axes, bounded by `3·tanh`. Reconstructed over the 16 windows (`bodylf_operator.py:11-40`),
  multiplied by a per-window sigmoid `confidence_head`, and added: `v = branch_mean + conf·DCT_residual`
  (`query_context.py:391-398`).
- **Auxiliary heads (outputs only):**
  - `uncertainty_head` (error scale);
  - `platform_head` (4-way);
  - `frame_head` (BODY vs WORLD_MIRROR, supervised on drones only, `training.py:1045-1070`).
  - Randomising these heads leaves the velocity bitwise unchanged (`README.md:321-324`).
- **Platform handling:**
  - inside the network: none (no gating, no MoE); test `platform_id = -1` (`network_prior.py:120-121`);
  - outside the network: **rule-based per-trajectory detectors** route trajectories to parameter-free physics
    operators (see "Inference").
- **Parameter split (inferred):** the 8 bi-GRUs dominate at ≈4.4 M each, ≈35 M total. The transformer is ≈4.7 M.
- **Post-network learned part:** `SharedPhysicsReadout`, an MLP 18 → 12 (tanh) → 3 with **267 parameters**
  (`exact_mean_readout.py:12-31`).

## Targets & losses

- **Target:** the official per-window mean body velocity. With a phase shift it is recomputed exactly as the mean of
  dense `vel_body` over the shifted window (`data.py:212-244`). No dense/sub-second targets in the final:
  `dense_bins_head: 0`, `subvelocity: 0`.
- **Loss** (unscheduled weighted sum, config `loss:`, `training.py:275-1040`):

  | term | weight | what |
  |---|---|---|
  | `ave` | 1.0 | smooth Euclidean error `sqrt(|e|²+ε²)−ε`, ε=1e-3, **macro-averaged platform → trajectory → window** like the metric (`losses.py:22-90`) |
  | `direct_ave` | 0.25 | same on the 8-branch mean before the DCT residual |
  | `branch_ave` | 0.25 | same per branch, averaged over the 8 branches |
  | `branch_decorrelation` | 0.1 | mean off-diagonal correlation of the 8 branches' residuals (prediction − target) per chunk (`training.py:928-944`) |
  | `body_dct` | 0.2 | smooth-L1 between predicted DCT coefficients and the DCT projection of `(target − direct_velocity.detach())` over the 16 windows (`training.py:964-986`) |
  | `uncertainty` | 0.05 | `|e|/s + log s`, s = softplus(error_scale) (`training.py:834-839`) |
  | `path_shape` | 0.05 | **aimed at ATE20.** Integrate prediction and target with GT quaternions into world paths and match SE(3)-invariant Gram signatures of displacements at horizons 2/4/8/16 windows (`losses.py:334-412`) |
  | `platform_aux` | 0.1 | platform cross-entropy |
  | `so3`, `subvelocity` | 0 | off |
- No exact-ATE20 loss in the final (`exact_ate20` exists, `advanced_runner.py:1201-1213`, weight absent).

## Training

- **Two stages:**
  - (1) a **warm start** trained on **released train only** (`DF1-BRANCH8-H64-FULL50-GB10-S17`, sha `8742f820…`).
    Its recipe and the cost of its ancestors are not stated; the lineage DF1 (16-window) → BRANCH8 → H64 query
    context is inferred from comments, `query_context.py:1`.
  - (2) every deployed member fine-tunes that warm start on **train+val (all 475 trajectories)** for a **fixed 50
    epochs** and keeps the terminal EMA, with no epoch selection (`report_thisray.md:120-139`).
- **Fine-tune hyperparameters** (`df1_branch8_h64_trainval50_gb10_s17.yaml`):
  - AdamW, LR **2e-5**, weight decay 0.01;
  - cosine to 5 % of peak, no warmup, over 50 × 512 steps (`advanced_runner.py:2439-2466`, `runner.py:148-169`);
  - grad-clip norm 1.0 (`advanced_runner.py:2561`);
  - AMP, **batch 4 chunks**, **2,048 chunks per epoch**;
  - **EMA 0.999**;
  - encoder not frozen (`freeze_window_encoder: false`);
  - seeds 17 and 18.
- **Sampling:** `platform_cycle_training`: the platform order is reshuffled every 4 draws, then a uniform trajectory,
  then a uniform chunk start (`sampling.py:54-71`). Training chunk stride is 1 window (`stride_windows_training: 1`).
  Short trajectories are padded to 16 windows, not dropped.
- **Augmentations:**
  - **Phase shift:** one offset per chunk, a multiple of 5 samples in [0, 195], shared by query and context;
    labels recomputed exactly (`torch_bridge.py:190-202`, `data.py:239-240`).
  - **Sequence-constant sensor bias:** accel uniform ±0.1 m/s², gyro ±0.002 rad/s per chunk, the same for query and
    context (`advanced_runner.py:689-704`, `augment.py:158-181`).
  - **Rotation:** the only difference between the three recipes.
    - `TV`: none;
    - `A2`: tilt about a random axis perpendicular to the chunk-mean specific force, uniform in ±45°, p=0.5;
    - `SO3`: Haar-uniform rotation, p=0.5 (`body_tilt.py:196-273`).
    - Both rotations apply only to an allowlist of **147 BODY-stored train trajectories** (all platforms). Val and
      the WORLD-stored drones are never rotated, because rotating a world-frame specific-force stream is physically
      wrong (inferred reason).
  - **No time dilation** in the final. Rescaling fast windows in time was analysed and rejected.
- **Weight soup:** uniform float64 average of the members' EMA weights, all from the same warm start.
  - **S-C3** = {TV, A2, SO3} at seed 17; **S-C6** adds the same three at seed 18.
  - Train-only "twin" members (same recipes, trained on train only) were built so the chain could be evaluated on val.
- **Readout fit:** 300 AdamW steps, seed 17, AVE loss, on the 80 val trajectories. The input prior is the
  **train-only twin soup**, so the readout never sees a prior trained on the trajectories it is fitted on. Candidates
  were compared with 3-fold out-of-fold readouts; the deployed readout is refit on all 80 (`README.md:340-345`).
- **Compute:** **5.05 NVIDIA GB10 trainer-hours** retained: warm start 1.140 h, TV s17 2.745 h, SO3 s17 1.169 h. The A2
  clock and the ancestors were not retained. Seed-18 members used 8.13 Kaggle T4 session-hours (an upper bound).
  **61 Kaggle submissions** in total (`report_thisray.md:22, 152`).

## Inference

Order, per `inference.py:208-222` and `physics.py:182-247`:

1. **Network prior with stride-1 multi-view TTA.** Every 16-window query block at stride 1 window (`network_prior.py:104`),
   each with its 64-window context. A window is covered by 1–16 views (16 in the interior). The prior is the
   **coordinate-wise median** over views of the branch-mean + DCT output (`network_prior.py:149`). An interior window
   depends on up to 39 past and 39 future windows. The network runs in batches of 8 for bitwise reproducibility.
2. **Shared physics readout (all trajectories).** For each **16-window chunk**, `trajectory_proposals`
   (`exact_mean_physics.py:140-188`) fits two **strapdown-consistent velocity sequences to the network prior** by least
   squares on exact per-sample window means:
   - **BODY law:** gyro integrated as body rotation. Unknowns: initial velocity (3), gravity in the chunk-start
     frame (3), accel bias (3). Linear LS (`exact_mean_physics.py:118-135`).
   - **WORLD law:** rotation integrated from `diag(1,−1,−1)·gyro` as a world rate, and `force + (0,0,−9.81)`
     integrated in the world frame. Unknowns: initial velocity, drift, and an unknown rotation, alternating LS with a
     Kabsch/Procrustes step, 25 iterations (`exact_mean_physics.py:100-117`).
   - **18 chunk features:** per-proposal RMS correction (absolute and relative), prior speed mean/std/jerk, |f|
     std, |f|−9.81, gyro RMS/std, BODY–WORLD disagreement, chunk fill, LS rank and condition, |mean f|.
   - **Output:** `softmax([0, log_softmax(−r/0.10)] + MLP(z))` over {prior, BODY, WORLD}, where r = the RMS
     correction in m/s. The proposal that needs the smaller change to the prior gets more weight, and the MLP
     corrects (`exact_mean_readout.py:23-31`). One weight vector per chunk.
   - Test effect: **−0.03217** on the full test set.
3. **Rule detectors per trajectory, from raw IMU only** (`detectors.py:56-101`, statistics in
   `vendor/scripts/r15/l4a_family/analyze.py`):
   - Statistics at low-pass 0.5/1/5 Hz:
     - `rot_ratio` and `corr_body`: RMS ratio and correlation between `d/dt f_lp` and the rotation-only prediction
       `−ω×f`, both perpendicular to f. A world-frame stream gives corr ≈ −1;
     - `gait`: 0.8–4 Hz share of the |acc| spectrum;
     - `mean_tilt`: angle of the mean specific force from sensor z;
     - `hf50`: share of power ≥ 50 Hz;
     - `still_frac`, `std|acc|`, duration.
   - Rules:
     - BODY: `rot_ratio ≤ 1.2 ∧ gait < 0.35 ∧ |corr_body| ≤ 0.45 ∧ tilt ≥ 3°`;
     - WORLD: `corr_body ≤ −0.45 ∧ tilt ≤ 3.5° ∧ rot_ratio ≤ 1.6 ∧ hf50 ≤ 0.10`;
     - ground gate `tilt < 30° ∧ dur > 60.5 s ∧ rot_ratio ≥ 1.43`, then `22.6885·still_frac + 11.4416·ln(std|acc|) − 9.6867 > 0` → dog, else car;
     - human: `tilt > 60° ∧ dur > 300 s`.
   - The main pipeline fires BODY/WORLD if any of the 0.5/1/5 Hz variants fires; this union was **chosen with test
     feedback**.
   - On the 475 released trajectories:
     - BODY fires on 50 (all BODY drones, of 52);
     - WORLD on 278 (all WORLD drones, of 285);
     - dog on 41 (40 dog, 1 car);
     - car on 56 (55 car, 1 dog);
     - human on 33/33.
   - So the rules effectively recover platform and frame family (`README.md:438-449`).
4. **BODY stage (racing drones), "rotor-drag smoother"** (`replay_frozen_body_v4b_20260912.py:145-221`,
   `l1_pareto/core.py:585-630`). One whole-trajectory `scipy.least_squares` (trf):
   - Unknowns: initial velocity, gravity direction (2), accel bias, gyro bias, thrust axis (2), log drag k (pinned to
     **k=0.30**).
   - Residuals at 10 Hz:
     - **rotor drag**: `f⊥ + k·v⊥ = 0` perpendicular to the thrust axis, using the 10 Hz low-passed specific force;
     - a levelling term (only in the network-free solve);
     - **ZUPT** on samples where the 2-s rolling std of |gyro| is below 0.02;
     - bias priors;
     - in the hybrid solve, window means vs the prior with σ = `speed_sig` = `clip(1/√(1+(|v̄|/3)²), 0.35, 1)`.
   - It first solves **without the network**. If that mean speed is ≥ 2 m/s and ≥ 1.4× the prior's mean speed, the
     prior is **rescaled by the ratio** before the hybrid solve (the rescale fixes the network under-predicting fast
     flights).
   - Fallback to the prior if any window is non-finite or exceeds 30 m/s.
   - Test effect: **−0.03957**, the largest single increment.
5. **WORLD stage, G1 (drone-B):** `w1_fuse` (`replay_frozen_world_w1_20260912.py:228-266`).
   - Attitude `Φ(t)` integrated from the mirrored gyro; world velocity `U = ∫(f − g·e_z)`.
   - Fitted to the prior by alternating LS and Kabsch: initial rotation R0 (24 starts = 12 yaws × 2), v0, and two
     accel-bias terms (design blocks `v0`/`b`/`c`). A constant gyro bias comes from Nelder–Mead (7 starts), then a
     Huber refit.
   - The network-minus-physics discrepancy is smoothed with a Gaussian of σ = 1 window and added back
     (a complementary filter).
   - Anomaly gate keeps the prior if the median residual exceeds 0.657 m/s or the mean change exceeds 0.193 m/s.
   - G1 switches to the pure physics solution when a Whittle-spectral misfit statistic
     `median σ_p / (mean|prior| + 0.1)` exceeds 0.1198 (`physics.py:95-130`).
6. **WORLD G2:** runs right after G1 (`world_g2.py`, `vendor/l16/{att16,g2_stage}.py`).
   - IMU-only attitude: propagate the stored world-frame gyro rate from R0 (`R_{k+1} = Exp((g − R_k b)dt) R_k`), with
     R0 and the body gyro bias fitted by LM so the thrust axis `R e_z` matches the low-passed world specific force
     (drag-corrected, k=0.39).
   - Then one whole-trajectory accel integration, and per **20-window segment** a fit of (v0, accel bias), plus one
     body-heading gauge α fitted to the G1 output.
   - **0.5/0.5 blend** with G1.
   - A frozen selector accepts the result only if `heading_uniqueness ≥ 5 ∧ speed_ratio ≤ 1 ∧ misfit_q90 ≤ 2.5° ∧ n ≥ 10`;
     the thresholds were picked from a 101,160-row grid on train.
   - Accepted 20 of the 34 WORLD test trajectories.
7. **Ground stages, segmented strapdown + prior least squares** (`replay_frozen_dog_v3_20260912.py:115-216`, `g4_hyb_copy.py`).
   - Unknowns per segment: initial velocity, gravity direction (2), accel bias; the gyro bias goes through an outer
     trf. The fit is linear in the rest (variable projection).
   - Residuals: the prior (σ=1 per axis per window), ZUPT at 10 Hz on still samples, bias priors. No
     non-holonomic constraint.
   - Segments overlap by half and are blended with hat weights.
   - **dog and human:** 30 s segments, blended **0.5/0.5 with the prior**. The human stage reuses the dog operator,
     chosen in a pre-registered test on val only.
   - **car:** 60 s segments, with a gyro+accel still detector, and no outer blend.
8. **Optional final gain:** ×1.02 on windows with speed ≥ 1 m/s. **Not used in either final** (it worsened public).
- **TTA, averaging and ensembles:**
  - stride-1 temporal multi-view median (above); no rotation TTA;
  - EMA + uniform weight soup;
  - 8-branch averaging inside the net;
  - **no prediction ensembles of separate networks**.
- **Runtime:** 1,532–2,634 s on a shared GB10, 2,040–2,067 s on a T4; peak 489–601 MiB GPU, ~2 GiB RAM. The physics
  stages run single-threaded on CPU (455–719 s) (`README.md:221-231, 678-706`).

## Data quirks handled

- **Two sensor "storage laws" for drones** (`fable_dynsynth.py:17-30`, `att16.py:1-15`). This is the precise version of
  our "drone-B gyro-z inverted" note.
  - **BODY** (52 drones, plus every car/dog/human): `acc = Rᵀ(a_w + g·e_z)`, `gyro = ω_body`. The 52 match our
    DIGEST's racing drone-A set (`drone_train_0000–0042` + `drone_val_0000–0008`) (inferred).
  - **WORLD_MIRROR** (285 drones = drone-B): `acc = a_w + g·e_z`, i.e. **world-frame specific force**, about 4 Hz
    low-passed; `gyro = diag(1,−1,−1)·ω_world`, about 8–10 Hz low-passed with ~6 ms delay. The physical attitude is
    `R_p = S R_q S` with `S = diag(−1,1,1)`.
  - Labels equal `mean_t R(t)ᵀ v_w(t)` to 1e-5 on 335/337 drones and on all 475 trajectories.
  - Handling: every physics proposal is computed under both laws, and the WORLD stages integrate the accelerometer
    **unrotated**.
  - A published `mean|f_xy| > 0.5` fingerprint mislabels 41 of 48 val drones as body-frame when only 9 are
    (`features/physics.py:13-16`).
- **Gravity estimation horizon:** a 1-s mean leaves a median 5.75° drone tilt error (≈0.736 m/s if integrated). An 8-s
  gyro-derotated average gives 2.11° (0.231 m/s; world drones 0.662 → 0.185 m/s) (`features/physics.py:357-363`). The
  final network does not use this; the physics chain estimates gravity per 16-s chunk or per trajectory instead.
- **Accel-bias sphere fit failed:** fitting gravity plus bias from 1-s window means absorbs the platform's dynamics
  (median |b| pinned at the 1.0 cap) (`features/physics.py:178-190`).
- **Sensor families** (`augment.py:186-196`):
  - one drone hardware family has a 200× accel noise floor (0.974 vs 0.0042 m/s²) and 46× coarser quantisation; the
    model scored 0.743 on it vs 0.225 on all of val, and 9 of 45 test drones are nearest that cluster;
  - another family reports |g| = 11.98 m/s² (a 22 % accel scale error), has no val coverage, and has 5 test
    trajectories nearest it.
  - A sensor-degradation augmentation (scale, noise, quantisation) exists but is **off** in the final.
- **Test drone shift:** test drones are in the "dynamic" linear-acceleration regime 56.8 % of the time vs 32.8 % (train)
  and 25.8 % (val). At matched speed, drone error is 1.967× higher in dynamic windows (`sampling.py:253-257`).
  Regime reweighting and DynSynth (exact synthetic linear-acceleration augmentation) were built; both are off in the
  final.
- **Dogs:** seven dog trajectories have a broken orientation channel (`fable_dynsynth.py:36-37`), and two are formally
  WORLD_MIRROR with meaningless gyro residuals (`training.py:1060-1063`).
- **Two-IMU racing flights:** not handled in the finals. The probing branch "copied or fused predictions between test
  trajectories that appear to record the same flight with two sensors" (excluded, `report_thisray.md:275-279`).
- **IMU/GT time offsets:** not handled in the finals (not stated). Research PHM hypotheses with 150/300 ms lag exist
  (`features/physics.py:33-38`) but are unused.
- **Rotor-drag physics:** body specific force sits 5.85° from gravity and 7.85° from body z; the drones fly
  drag-balanced, so a thrust-along-z prior is wrong (`fable_dynsynth.py:30-34`). Drag coefficient: k ≈ 0.39 for
  WORLD drones (`att16.py:9`), k = 0.30 in the BODY smoother.

## Reported results

- **Kaggle final submissions (two selected):**

  | candidate | weight set | Kaggle id | public | private |
  |---|---|---|---|---|
  | `D_union_H_G2` (primary in the report) | S-C3 | 56353966 | 0.22610 | not stated |
  | `D_union_H_G2_SC6` | S-C6 | 56353958 | 0.22738 | not stated |

  Kaggle private 0.15769 (`data/lb/private.csv`) is the team's ranked score, presumably the better of the two finals;
  which one is not stated.
- **Public LB #1 at 0.20074:** this is one of three submissions (56324940/56325119/56325141) from a branch that probed the
  leaderboard and the official scoring service. It used per-trajectory selection over previously scored candidates
  and copied predictions between two-IMU twins; it was stopped on 2026-09-18 (`report_thisray.md:267-286`). The
  0.20074 = that branch is inferred from "one of those files still holds our best Public score".
- **Official scoring service, all 89 test trajectories** (`report_thisray.md:352-358`):

  | candidate | score | ATE20 | AVE | RTE (5 s) |
  |---|---|---|---|---|
  | `D_union_H_G2` (S-C3) | **0.18775** | 0.59363 | 0.13676 | 0.68528 |
  | `D_union_H_G2_SC6` | 0.18835 | 0.59437 | 0.13738 | 0.68723 |
  | organizers' baseline | 0.538 | 1.261 | 0.461 | — |
- **Per platform, S-C3, full test** (`report_thisray.md:369-375`). Drone is **49.5 %** of the score from 6.8 % of
  windows.

  | platform | trajectories | ATE20 | AVE | share of score |
  |---|---|---|---|---|
  | car | 18 | 0.38180 | 0.07493 | 14.7 % |
  | human | 10 | 0.84750 | 0.06854 | 21.9 % |
  | dog | 16 | 0.33379 | 0.07565 | 13.9 % |
  | drone | 45 | 0.81144 | 0.32793 | 49.5 % |
- **Component ladder** (full test, S-C3, sequential, order-dependent; `report_thisray.md:360-365`):

  | step | score | Δ |
  |---|---|---|
  | network only | 0.27222 | |
  | + shared readout | 0.24005 | −0.03217 |
  | + BODY | 0.20048 | −0.03957 |
  | + WORLD G1 / dog / car | 0.19503 | −0.00545 |
  | + human / G2 | 0.18775 | −0.00728 |

  The **physics chain after the readout** is worth **−0.05230**; end to end **−0.08447**.
- **Public by candidate** (`README.md:111-117`):

  | candidate | public | note |
  |---|---|---|
  | `D_union` | 0.23548 | full test 0.19503 |
  | `D_union_H` (+human) | 0.23035 | |
  | `D_union_H_G2` | 0.22610 | |
  | strict `B_H_G2_SC6` | **0.28152** | drops the two test-informed choices: BODY detector at 0.5 Hz only, σ=1. Differs from the main candidate on only 11 BODY trajectories (345 rows). The two extra BODY firings plus `speed_sig` are worth ≈0.054 on public (inferred) |
  | gain variants | 0.22815 / 0.27978 | |
- **Val80** (train-only twin priors, readout 3-fold OOF):
  - `D_union_H` chain: S-C3 **0.1712469**, S-C6 **0.1709900**;
  - with G2: **0.169031** / **0.168824**;
  - a label-picked perfect G2 selector would give 0.168364 (headroom 0.00046) (`report_thisray.md:157-163`, `README.md:540`).
  - (inferred caveat) Detector thresholds and the readout were tuned or fitted on val, so these numbers are optimistic;
    the network part is held out. Our val numbers use the same score constants, so 0.169 vs our 0.218 is roughly
    comparable but flatters them.
- **Validation → public transfer:** of six one-change comparisons, the three val gains ≤ 0.0013 (the soup choice and
  two fast-window gains) all flipped sign on public; the three ≥ 0.0014 kept it. The human and G2 stages transferred at
  about 1.9× their val gain (`report_thisray.md:174-179`).
- **Fast-window gain (rejected):**
  - leave-one-out on val −0.00103 (main) and −0.00138 (strict); bootstrap p95 −0.00093;
  - leave-one-platform-out: car −0.00122, dog +0.00019, drone −0.00282, human −0.00084;
  - yet public went 0.22738 → 0.22815 (`README.md:541-551`).
- **Remount robustness** (S-C6): train-only twin degradation 74.5 % average / 123.4 % worst; final chain in-sample
  133.7 % / 209.6 % (`report_thisray.md:293-300`).
- **Physics-feature probe on val** (cross-fitted): correcting drone predictions with explicit strapdown features moved
  val **0.225313 → 0.201760**. The whole gain sits in the 39 world-frame val drones (per-trajectory AVE 0.3064 → 0.2068);
  the shuffled control gave 0.229672. The most valuable feature family was the **unrotated accelerometer integral**
  (`features/physics.py:1-12`).

## What was tried and did not work

From `report_thisray.md:223-242` unless noted:
- **Geometric median across the 8 branches** instead of the mean: val **+0.014760** (AVE +5.5 %, ATE20 +10.0 %).
- **Per-trajectory rotor-drag coefficient:** well identified on 48/52 BODY drones, yet substituting it gave +0.000153,
  freeing it +0.000167, and a global median −0.000047. Even a label-picked k over 0.15–0.40 is worth only −0.00066.
  An accurately identified physical parameter did not turn into score.
- **Physics test-time adaptation** (fitting each trajectory's physics at inference): the fit objective fell > 99 % on all
  16 pre-registered val trajectories, but **11/16 got worse**. Every trajectory ≥ 121 windows got worse; one
  1,029-window trajectory reached 59.6× the network speed. It helped all 4 drones and hurt all car and human ones.
- **Rotation augmentation as an invariance fix:** the remount proxy gap fell 93.3 % on car, but the official all-89 score
  moved only −0.00139, below their 0.002 adoption bar. Kept only for soup diversity.
- **Direction-targeted loss for drones:** direction error 20.433° moved by 0.054° (needed 1.5°); 149 GB10-min.
- **Averaging 5 independently trained priors:** 20.433° → 20.517°, worse than the best single member (20.285°).
- **Lowering the BODY rescale speed floor** 2 → 1 m/s: BODY AVE +0.0299 m/s, worst trajectory +0.2532, val +0.0014.
- **Fast-window gain** ×1.02 (see above): public worse.
- **Task-vector composite fine-tuning:** val −0.0005 (bar −0.0010).
- **Time rescaling of fast windows:** implied 19.0/18.2 m/s vs a released max of 10.35 m/s; +0.018 to +0.020.
- **Privileged-label supervision probe:** −0.000169 / +0.000082 (bar −0.002).
- **Sphere-fit accel bias + gravity split:** failed, |b| pinned at the cap (`features/physics.py:178-190`).
- **Explored in code with no result stated:**
  - architecture: MIMO/Hydra branches, OMEGA branch ensemble, platform-residual MoE heads, histogram/categorical
    velocity, joint velocity samples, velocity factor graph, frame-token decoder, full-halo token attention, H128
    hierarchical context;
  - augmentation: DynSynth exact linear-acceleration augmentation, contract-synth BODY↔WORLD paired views, world-yaw
    views, regime importance weights;
  - targets and losses: dense sub-window bins (with a shuffled-bins causal control), exact differentiable ATE20 loss;
  - (module docstrings, `vendor/src/tartanimu/`).
  - None is in the final config.

## Compared with our model — ideas we do not have yet

**Compliance with our rules first:**
- Their **official-scoring-service use on all 89 test trajectories** and the probing branch violate our rule "never use
  the HF scoring Space on test".
- Several chain choices were **made with test feedback**: the detector union, `speed_sig`, the
  rescale-then-smooth form, the 1 Hz detector low-pass and the soup recipe pool (`README.md:506-516`). We would have to
  re-derive all of them on val.
- The **rule-gated routing** of trajectories to physics operators recovers platform/frame almost perfectly. It routes
  to parameter-free solvers, not trained experts, and they disclosed it for the organizers to judge. Whether it was
  accepted is not stated; official rank 7 vs Kaggle 6 hints at no penalty (inferred).
- Under our rule ("no inferring the platform … to route") it is a grey zone. The clean variant for us: **run every
  physics operator on every trajectory and let one shared learned readout mix them**, as their stage 2 already does.

**Rough calibration (inferred):** their network-only prior scores 0.272 on the full test. Splitting our 0.359 public /
0.237 private with the same public/private weighting as theirs (≈0.44 / 0.56) puts us near ≈0.29. So the gap between
us and them is mostly the **−0.084 physics chain**, not the network.

Ranked by expected value for us:

1. **Use the correct sensor law for drone-B in our strap-down features.** For 285/337 drones the accelerometer is already
   world-frame specific force (`acc = a_w + g·e_z`) and the gyro is `diag(1,−1,−1)·ω_world`. Our 15 features rotate the
   accelerometer by gyro integration as if body-frame, which is wrong for ~85 % of drones.
   - Fix: add the **unrotated** world-frame integral `∫(f − g·e_z)` and the mirrored-gyro rotation, and emit both laws
     so the network picks.
   - Evidence: their cross-fitted val probe, **0.2253 → 0.2018**, entirely inside world-frame drones (AVE 0.306 → 0.207).
   - Effort: **low** (feature code plus one ~$1.5 retrain).
2. **Post-hoc strapdown projection readout** (`exact_mean_physics.py`, `exact_mean_readout.py`). Per 16-s chunk:
   - least-squares fit a BODY-law (9 parameters: v0, gravity, accel bias) and a WORLD-law (v0, drift, Kabsch rotation)
     strapdown velocity sequence to our predictions;
   - mix {prediction, BODY, WORLD} with softmax weights anchored on how much each proposal changes the prediction;
   - learn a tiny 18→12→3 MLP correction on **our train-only model's val predictions** (exactly their twin recipe;
     3-fold OOF to evaluate), then apply it to the train+val model.
   - Evidence: **−0.032** on the full test.
   - Effort: **medium**, numpy/CPU only, no network retraining, rules-clean (one shared readout for all trajectories).
3. **Rotor-drag whole-trajectory smoother for racing drones** (`replay_frozen_body_v4b_20260912.py`). Strapdown plus the
   pseudo-measurement `f⊥ = −k·v⊥` (k=0.30) gives absolute speed observability for multirotors. A network-free solve
   rescales an under-predicted prior (≥ 2 m/s and ≥ 1.4×), then a hybrid solve uses the prior with speed-dependent σ.
   - This targets our worst error source, the fast drone-A flights.
   - Evidence: **−0.040** on the full test, the largest single step. The strict detector variant's public was worse by
     0.054, which shows how much rides on firing it on the right trajectories.
   - Effort: **medium–high** (scipy `least_squares` per trajectory, plus gating). Rules-clean route: compute it for all
     trajectories and feed it as a third or fourth proposal to the readout in idea 2.
4. **Segmented strapdown + ZUPT + prior smoother for ground platforms** (30 s segments for dog/human with a 0.5/0.5
   blend, 60 s for car). It is our strap-down math solved as a smoother with zero-velocity updates.
   - Evidence: part of −0.005 (G1/dog/car) and −0.007 (human/G2). The human stage alone transferred at ~1.9× its val gain.
   - Effort: **medium**. Also a candidate readout proposal.
5. **Stride-1 multi-view TTA with a coordinate-wise median** (each window seen in up to 16 different query blocks,
   ±39 windows of context) instead of our 16-s-stride Hann average.
   - Evidence: no ablation stated.
   - Effort: **trivial** (more CPU forward passes).
6. **EMA (0.999) plus a weight soup of short fine-tunes from one warm start** (different augmentation recipes and seeds,
   fixed terminal epoch). We have neither EMA nor checkpoint averaging.
   - Evidence: S-C6 vs S-C3 val −0.00026, reversed on test; the gain of soup vs single member is not stated.
   - Effort: **low** for EMA, **medium** for the soup (3–6 extra fine-tunes).
7. **Two-stage schedule:** train-only warm start, then 50 epochs × 2,048 chunks on train+val at LR 2e-5 cosine. It is
   cheaper than retraining from scratch on train+val and keeps a train-only twin for val work.
   - Evidence: none isolated.
   - Effort: **low**.
8. **Sequence-constant sensor-bias augmentation** (accel ±0.1 m/s², gyro ±0.002 rad/s), which we do not have.
   - Evidence: not ablated.
   - Effort: **trivial**.
9. **Loss shaped like the metric:** smooth Euclidean AVE macro-averaged platform → trajectory → window (we rely on
   sampling for the balance), plus a **multi-horizon SE(3)-invariant path-shape loss** (w 0.05, horizons 2–16 windows)
   aimed at ATE20, and an uncertainty NLL.
   - Evidence: not ablated.
   - Effort: **low**.
10. **Capacity:** per-window 4-layer transformer (25 tokens, d=384) plus **8 parallel bi-GRUs (hidden 384) averaged**,
    with a branch-decorrelation loss and a DCT-8 low-frequency residual over each 16-window block. That is 43.7 M
    parameters vs our ~0.7 M (inferred: 158 K CNN + ~0.55 M bi-GRU).
    - Evidence: none isolated; the geometric median over branches was much worse than the mean (+0.0148).
    - Effort: **high** (GPU training).
11. **Rotation augmentation** (tilt ≤ 45° or SO(3), BODY-stored trajectories only).
    - Evidence: −0.00139 on the full test, below their own bar.
    - Effort: low. Lowest priority. Never rotate WORLD-stored drones.
12. **Known test shift to design against:**
    - test drones are far more dynamic than val (56.8 % vs 25.8 % of windows);
    - a noisy drone sensor family covers 9/45 test drones;
    - a |g| = 11.98 family has 5 test trajectories and no val coverage.
    - Argues for scale/noise/quantisation augmentation and for not trusting tiny val gains: their gains ≤ 0.0013
      flipped sign on public.
