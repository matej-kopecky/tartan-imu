# 1. Marco — private 0.12340

Kaggle: private 0.12340 (rank 1), public 0.20589 (rank 2 on public; thisray 0.20074 was 1st), 112 submissions,
members `korabberisha`, `ranaalkhourymaroun` (`data/lb/`). Official top 10 of 2026-09-27 (score + report
quality): 1st. Authors on the slides: Rana Alkhoury Maroun and Korab Berisha, "Team Marco, London".

**One-line summary.** One 41.3 M-parameter Conformer predicts 10 Hz and 1 Hz body velocity plus a per-axis
uncertainty and a platform posterior; then a fixed, per-recording physics estimator (a sparse Gauss-Newton
factor graph over velocity, gravity, biases, scale, rotation and lever arm, plus a separate world-frame fit for
most drone recordings) corrects the network. On their validation subset this step takes 0.16467 → 0.12505
(−24.1 %).

- **Sources read:**
  - `external/winners/01-marco/README.md` (license header only), `requirements.txt` (torch 2.5.1, numpy 2.2.6,
    pandas 2.3.3, scipy 1.15.3), `inference.py` (3,019 lines, read in full), `submission.csv` (30,644 rows),
    `model.pt` (LFS pointer, 165,292,314 bytes; not downloaded).
  - `external/winners/01-marco-drive/Marco_IMU_Challenge_talk.pdf`: IROS 2026 workshop talk, 14 slides, read
    in full; cited below as "slides p.N".
  - No training code, no config files and no technical report in either location. `inference.py:91` mentions
    "blocks 4, 8 and 12 in the report", so a report exists, but it is not available locally.
- **External links:** HF repo https://huggingface.co/Marco-intelligence/tartanimu-marco (git remote, single
  commit "Upload 4 files", 2026-09-24; also on slides p.14). No GitHub repo was found.
- **Not stated anywhere locally:** optimizer, learning rate, schedule, batch size, chunk length used in
  training, augmentations, loss weights, seeds, compute. Most of the "Training" section is therefore empty.

## Input & preprocessing

- 200 Hz, 6 channels `[ax ay az gx gy gz]`, plus the recording's timestamps (slides p.4). Whole recordings are
  read and cut into whole windows (`inference.py:620-653`).
- **Fixed scaling, no centering:** accel / 9.81, gyro / 0.77 (`inference.py:83-84, 534-535`). Gravity stays
  in the signal.
- **Dual-frame input, 12 channels** (`DualFrameConditioning`, `inference.py:477-500`; slides p.5): `[a, g,
  a_aligned, g_aligned]`.
  - Gravity direction = a mask-aware centred moving average of the accelerometer over 401 samples (≈2 s)
    (`inference.py:99, 494-495`).
  - Both accel and gyro are rotated by the shortest arc that takes this direction to −z (`gravity_align`,
    `inference.py:409-428`). There is no yaw estimate.
  - A parameter-free **frame gate** decides, per recording, whether the gyro slot of the aligned copy holds the
    aligned gyro or the raw gyro: `gate = sigmoid((stat + 0.45)/0.12)` (`inference.py:486-499`). `stat` is
    +10 when the median absolute second difference of the raw gyro is above 0.003 rad/s (a body-frame noise
    floor), otherwise −10 (`inference.py:448-462`). It is forced to +10 when the median of a "gravity-rate vs
    gyro" agreement cosine exceeds −0.147 (`inference.py:431-445, 489-490`). The gate exists because most
    drone recordings carry a world-frame IMU (see "Data quirks").
- **Tokens:** a residual conv stem turns 200 Hz samples into 10 Hz tokens (20 samples per token, 10 tokens per
  window) (`inference.py:64-68, 241-269`).
- **Physics/strap-down features are not fed to the network.** All physics lives in the numerical stage after
  the network. That stage uses token-mean specific force and angular rate (`inference.py:811, 816-817`),
  per-token durations from the timestamps (`token_durations`, `inference.py:656-671`), and exact 200 Hz
  mean-difference factors (`_mean_moments`, `inference.py:2021-2047`).

## Architecture

- **Parameter count:** 41.3 M (slides p.4-5). This matches the 165.3 MB checkpoint at 4 bytes per parameter.
  The same weights serve every platform and context length.
- **Stem** (`ConvStem`, `inference.py:218-269`):
  - Three stages, widths 64/128/256, strides 2/2/5, kernels 7/7/11, two residual blocks per stage.
  - Uses "PositionalGroupNorm" (GroupNorm over channels at each time step, 8 groups) and GELU.
  - Token mask is applied at every stage. Final Linear 256 → 384.
- **Trunk:** 12 pre-norm Conformer blocks, width 384 (`inference.py:362-383, 503-544`; slides p.6). Each
  block has:
  - self-attention (8 heads, RoPE on Q and K, key-padding bias),
  - a convolution module (LN → pointwise 2d → GLU → depthwise k=15 → GroupNorm → SiLU → pointwise),
  - FFN 384 → 1536 → 384 (GELU).
- **8 learnable register tokens** are prepended to the data tokens (`inference.py:88, 512, 538`).
- **Soft MoE** in blocks 4, 8 and 12 (zero-based 3, 7, 11), 4 experts (`inference.py:91-92, 340-359`).
  - Expert 0 is the block's own FFN. Three more are stored, and a per-token linear softmax router mixes all
    four as `y0 + Σ w_e (E_e(h) − y0)`.
  - The router is "routing on content, not on platform" (slides p.6).
  - The trainer settings `moe_router_init_std 0.02` and `moe_expert_noise_std 0.001` (`inference.py:131-132`)
    suggest the experts were upcycled from the dense FFN (inferred).
- **Temporal context:** full bidirectional attention over one tile. Tiles are 60, 120 or 240 windows (600, 1200
  or 2400 tokens) (`inference.py:837-844`; slides p.4). The slides put the network's effective receptive field
  at about ±2 s (slides p.12).
- **Heads** (`inference.py:518-564`; slides p.7):
  - **dense velocity** per 10 Hz token, MLP 384 → 384 → 3;
  - **window velocity**: per-window mean and max over the 10 tokens (768) → LN → MLP 768 → 384 → 6, of which
    only the first 3 are read (`inference.py:521-522`);
  - **per-axis uncertainty**: LN → Linear 768 → 3 → softplus, clamped to [1e-3, 10] (`NLL_SIGMA_MIN/MAX`,
    `inference.py:105-106, 560-562`);
  - **platform classifier** on the mean of the 8 register tokens: LN → 384 → 128 → 4 (`inference.py:576-591`).
- "Auxiliary heads are fitted with the trunk frozen" (slides p.7). The trainer flag `calibrated_nll: True`
  (`inference.py:134`) suggests the uncertainty head was fitted with a Gaussian NLL after the trunk was trained
  (inferred).
- **Platform handling:** no platform index enters the velocity path (slides p.2, p.7). The posterior is used
  only afterwards, to route a recording to the numerical stage (see Inference). Checkpoint config:
  `router_policy "binary_ground"`, `router_ground_tau 0.9` (`inference.py:119-144`).

## Targets & losses

- Outputs: 10 Hz dense body velocity, 1 Hz window velocity, 1 Hz per-axis σ, and 4 platform logits (slides
  p.4, p.7).
- What the 3 extra window-head channels are trained on: not stated.
- Loss types and weights for the velocity heads: not stated. The uncertainty head is consistent with a
  calibrated Gaussian NLL (inferred from `calibrated_nll`). The platform head is a 4-way classifier, presumably
  trained with cross-entropy (inferred).
- Aimed at ATE20: nothing in the network loss is documented. The ATE-oriented work is the post-network physics
  estimator, which removes slow per-recording bias. Their slide on this: "a slow 0.05 m/s velocity bias is 1 m
  of drift after 20 s" (slides p.3).

## Training

- **Data split:** development used the 80-recording val split. Curves are labelled "validation score (80
  recordings)" (slides p.13), and the headline ablation uses 71 "development recordings" ("clean71", slides
  p.10, p.12). Which 9 recordings are dropped is not stated. Plausibly the 9 two-IMU racing-drone val
  recordings `drone_val_0000-0008` (inferred).
- **Train vs train+val for the final weights:** not stated. The "released lineage" is plotted with val scores
  up to about 820 k updates (slides p.13), which suggests the released trunk did not train on val (inferred).
  The numerical constants were tuned on labelled data including val: comments say "validation optimum",
  "validation plateau", "train + validation" (`inference.py:2326-2330, 2616-2628`).
- **Length:** about 0.8–1.0 M "cumulative supervised updates" (slides p.13, read off the chart). The run is
  described as a "released lineage" that was warm-started repeatedly (circles at about 265 k, 450 k, 630 k and
  820 k updates). A "rebuilt lineage" and six recipe variants reach the same band sooner. A "post-report
  continuation" added another 400 k updates. Batch size, sequence length per sample, optimizer, LR schedule,
  augmentations and seeds: not stated.
- **Compute:** not stated.
- **Generalization gap:** on training recordings the per-recording mean velocity error is 4–60× lower than on
  validation. Per class: car 7.1×, quadruped 4.4×, human 6.2×, aerial world-frame 16.0×, aerial body finer
  21.4×, aerial body coarse 60.1× (slides p.12).

## Inference

- **Tiled multi-context passes** (`predict_tiles`, `inference.py:748-826`; `context_passes`, `inference.py:837-844`):
  - Four passes of the same weights: 120 windows on the selected device ("base"), 120 windows on CPU with 5
    threads ("refine"; kept separate for bit-exactness), 60 windows ("body_aerial") and 240 windows ("human").
  - Tile stride is 30 windows for every context (`inference.py:110`). Tiles are combined with a cosine (Hann)
    taper with a floor of 1e-3, applied per token and per window (`inference.py:685-691`).
  - Window prediction = 0.5 × pooled dense velocity + 0.5 × window head (`DENSE_WINDOW_BLEND`,
    `inference.py:112, 799-808`). Variances are averaged with the same taper. The platform posterior is the
    mean softmax over tiles (`inference.py:797, 824`).
  - The disclosed passes count as TTA (shifted grids and multiple contexts). No rotation TTA. No checkpoint
    averaging, EMA or SWA is stated. One network, no ensemble.
- **Routing by posterior** (`route_binary_ground`, `inference.py:1451-1463`; `smooth_predictions`,
  `inference.py:1691-1749`; slides p.4):
  - If the ground mass P(car)+P(dog)+P(human) ≥ 0.9, the recording goes to its most likely ground platform.
  - Otherwise it goes to drone if P(drone) ≥ 0.5 or the 90th-percentile raw speed is above 5.8551 m/s
    (`inference.py:1846-1848`).
  - Otherwise it stays raw as an "unrouted car".
  - Drone recordings are then split by raw-IMU statistics. **World-frame** when the gyro or accel noise floor is
    below its cut. **Body-frame** when the median |2nd difference| is above 0.003 (gyro) and 0.05 (accel)
    (`inference.py:79-80, 713-715`). Body-frame recordings are then split into coarse and fine by accelerometer
    quantization.
- **Per-recording physics smoother** (`smooth_trajectory`, `inference.py:1218-1419`; factors in
  `_residual_and_values`, `inference.py:1074-1189`; slides p.9). It runs on 10 Hz tokens.
  - **States:** per token, `v` and `g` (gravity in body frame). Shared over the recording: accel bias `b_a`,
    gyro bias `b_g`, rotation `θ`, scale `s`, velocity offset `b_v`, and a lever arm `r` (ground platforms
    only).
  - **Network measurement factor:** `(s·R(θ)·v̂ + b_v − v − ω×r)/s`, weighted by 1/σ, with a Huber loss
    (δ = 3). σ = network σ^exponent × sigma_scale, clipped to [0.05, 5].
  - **Kinematic factor:** `v[k+1] − v[k] = Δt (f − b_a + g − ω×v)`, with σ_kin·√Δt.
  - **Gravity transport:** `g[k+1] = exp(−ω̂ Δt) g[k]`, with σ_grav·√Δt.
  - **Other factors:** gravity norm 9.81 (σ 0.05); priors on the shared block; zero-velocity factors on
    stationary runs.
  - **ZUPT rule:** |ω| < 0.02–0.03 rad/s, ||f| − g| < 0.10–0.15 m/s², predicted speed < 0.08–0.10 m/s, for
    ≥ 3–5 tokens (`inference.py:1466-1472, 1567-1589`, per-platform values in `1782, 1793, 1809`).
  - **Solver:** 3 Gauss-Newton iterations on a sparse arrow-structured system (sparse LU on the token block,
    dense Schur complement on the tail, `inference.py:1196-1215`).
  - **Guards:** if θ > 90°, the scale leaves [0.4, 2.5], or the lever arm exceeds 0.8 m, the fit is redone with
    θ and s frozen. If that also fails, the raw prediction is kept (`inference.py:1813-1819, 1357-1419`).
  - **Per-platform settings:** `sigma_scale` car 9.06, dog 63.7, human 72.7, body-frame drone 6.0. Plus
    per-platform σ_kin, exponents and priors (`GROUND_SMOOTHER` / `AERIAL_SMOOTHER`, `inference.py:1770-1863`).
  - **Speed gate:** ground recordings whose mean predicted speed is below 0.33 m/s stay raw
    (`inference.py:1866-1875`).
- **Ground/human refinement** (`inference.py:2181-2310`):
  - The same smoother is re-solved with exact 200 Hz mean factors: gravity-only for car, both factors for dog
    and human (`make_mean_solver`, `inference.py:2050-2156`). Re-tuned σ's for dog and human
    (`inference.py:2191-2212`).
  - Humans use the 240-window stream.
  - For dog and human, σ is scaled per window by `exp(−0.3·z)`, where z is the window's stationarity fraction
    centred within the recording (`inference.py:2160-2177`).
- **World-frame aerial fit** (`inference.py:2313-2604`; slides p.4):
  - World velocity is integrated directly from `imu_accel + [0, 0, −9.80665]`.
  - Body rotation comes from integrating the gyro with axis signs `[+1, −1, −1]`.
  - Fitted per recording, by robust least squares (soft-L1, scale 0.3) against the network's window velocities:
    initial velocity, accel bias, optional bias drift (recordings ≥ 30 windows), gyro bias (|·| ≤ 0.06,
    multi-start Nelder-Mead) and the initial rotation (Procrustes).
  - The fit replaces the prediction if the normalized residual is < 0.50. It is blended if the residual is
    ≥ 0.40 (`inference.py:2320-2328, 2565-2604`).
- **Body-frame aerial refinement** (`inference.py:2607-2761`):
  - Smoother with exact kinematic mean factors on the 60-window stream. Coarse-quantization recordings
    (accel LSB 9.81/1200, grid fraction > 0.00489) get σ_scale 18 and σ_kin 0.08.
  - **Scale guard:** if the fitted scale exceeds 1.10, the solve is redone with 25 iterations, and per-window
    speed is replaced by a **rotor-drag estimate**: 3.198 m/s per m/s² of 2 Hz low-passed lateral specific
    force (`inference.py:2616-2625, 2667-2694`).
  - Otherwise a bounded level calibration is applied when the drag/speed ratio is in (1.10, 1.15].
  - Fixed vertical offsets: −0.4 m/s (scale guard) or −0.6 m/s (mean velocity along gravity < −0.31 m/s)
    (`inference.py:2626-2655`).
- **Composition and calibration constants** (`compose`, `inference.py:1952-2012`; `compose_and_calibrate`,
  `inference.py:2878-2940`):
  - All rows × 1.008.
  - Ground rows: refined speed with direction 60 % refined / 40 % raw.
  - World-frame fused rows: speed 0.6 / direction 0.75 against the speed-gate frame. Marginal fits: scalar 0.75.
  - **Speed-dependent gain** `max(0.995 + 0.0075·|v|, 1.008)`. It is 1.008 up to 1.73 m/s, 1.0325 at 5 m/s and
    1.07 at 10 m/s.
  - Unrefined cars × 62/63. Unrefined aerial × 64/63, and × 1.06 more when the lateral specific force is in
    (0.32, 0.57) m/s².
- The rest of the code reproduces their exact float32/CSV rounding chain (`inference.py:1884-1911, 2815-2875`)
  and does not matter for us.
- The slides call this stage "no trained weights: fixed physical constants and thresholds" (slides p.9). The
  constants were nonetheless chosen on labelled train+val data (see Training).

## Data quirks handled

- **Drone frame conventions** (slides p.3, p.8): of 337 labelled drone recordings, 284 are **world-frame IMU**,
  29 are body-frame with finer quantization, and 24 are body-frame with coarse quantization.
  - Two raw statistics separate them: the gyro second-difference noise floor (world-frame ≈ 1e-4–2e-3 rad/s,
    body ≈ 0.01–0.2) and the share of grid-aligned accel samples (coarse ≈ 0.6–1.3 %).
  - Unsupervised clustering of all 475 recordings on 59 IMU descriptors (Ward cut) puts car and quadruped in one
    cluster, human in another, and splits drone over three. Clustering only the aerial recordings agrees with
    the two statistics (ARI 0.972).
  - World-frame gyro = world angular rate with y and z negated (`WORLD_FRAME_GYRO_SIGNS`, `inference.py:2321`).
    The accel is world specific force (`inference.py:2472`).
  - This explains the "drone-B gyro-z inverted / accel not a rotation of GT specific force" quirk in our notes
    (inferred).
- **Coarse accelerometer quantization** is detected and handled with separate smoother settings
  (`inference.py:2613-2615, 2633-2635`).
- **Lever arm** between the IMU and the label origin is estimated on ground platforms (`inference.py:1094-1096,
  1336`).
- **Stationary periods** get zero-velocity factors.
- **Timestamps** feed the token Δt and the exact mean factors (non-uniform sampling handled).
- **Fast racing rig:** 4 test sequences of one fast rig, 2 flights × 2 IMUs (slides p.11).
  - They are 0.39 % of test windows but 20.7 % of Marco's all-89 score. The "fast pair" alone is 14.1 % and the
    second flight 6.6 %.
  - Labelled speed support ends at 11.3 m/s (that rig's training flights: 11.0). Only 1,114 labelled windows
    are of the same class (body-frame, finer), out of 16,540 drone windows.
  - "No labelled window above 12 m/s; the network reproduces the rig's training flights." This is left
    unsolved. The rotor-drag speed path may partly target it (inferred).
- **Aerial dominance:** the 45 aerial test sequences are 6.85 % of windows but 56.6 % of the score (slides p.11).
- Two-IMU label disagreement and IMU↔GT time offsets: not addressed (not stated).

## Reported results

- **Kaggle:** private 0.12340 (rank 1), public 0.20589 (rank 2).
- **Validation, fixed network weights, "clean71"** (slides p.10):

  | stage | val score |
  |---|---|
  | network alone | 0.16467 |
  | core refinement | 0.14254 |
  | complete refinement | 0.12505 |

  - Overall −24.1 %; 62/71 recordings improve.
  - Δscore −0.0396, 95 % paired group-bootstrap CI [−0.0553, −0.0273].
  - Per-platform score reduction: car 18.2 %, quadruped 17.1 %, human 27.2 %, drone 27.0 %.
  - Per-platform AVE/ATE20: not stated.
- **Network alone on all 80 val recordings** ≈ 0.172 (released lineage ≈ 0.1717 at its last checkpoint,
  read off the chart on slides p.13). Recipe variants reach ≈ 0.171. The post-report continuation reaches
  ≈ 0.169. On that plot a "+ frame gate" curve jumps to ≈ 0.174 at ≈ 395 k updates while "unchanged" stays
  ≈ 0.169, and a single evaluation at 390 k reads 0.1911. All read off the chart, no explanation given.
- **Ablation, solver fitting horizon** (clean71, Δscore vs raw ×1e-3, slides p.12):

  | horizon | 2 s | 4 s | 8 s | 16 s | 32 s | 64 s | 128–256 s | whole |
  |---|---|---|---|---|---|---|---|---|
  | Δscore ×1e-3 | +1 | +3.5 | +2.5 | −5 | −10.5 | −12.5 | −13 | −13 |

  - Physics hurts at ≤ 8 s. 64 s reaches 95 % of the whole-recording gain.
  - Fitted accel bias: 9 body-frame drones ≈ 0.15–0.9 m/s², 32 ground recordings ≈ 0.001–0.035 m/s².
- **Network is blind to slow bias** (slides p.12): adding 0.3 m/s² accel bias changes the network output by
  0.005 (car/quadruped/human) and 0.019 m/s RMS (drone), against 0.30 m/s for a one-second integrator. Adding
  0.01 rad/s gyro bias: ≈ 0.
  - Their conclusion: the network "lacks the mechanism: a global per-recording estimate fed back to every
    window". This applies to ground platforms and world-frame drones.

## Compared with our model — ideas we do not have yet

Ranked by likely impact. Our model, for reference: val 0.218 train-only, private 0.237 train+val, about
0.75 M parameters (inferred: 158 K encoder plus a roughly 0.55 M BiGRU).

1. **Per-recording physics smoother on top of the network.**
   - *What:* fuse the network's dense velocity and σ with IMU kinematics, gravity transport and ZUPT, and fit
     shared biases, scale and rotation per recording.
   - *Evidence:* −0.0396 val (−24 %), every platform −17 to −27 %. Needs horizons ≥ 16 s, 64 s gives 95 % of the
     gain.
   - *Fit with what we have:* our 10-sub-step dense head already matches their 10 Hz tokens. Our finding that
     "pure strap-down does not work" does not contradict this: here the network supplies the absolute level
     and the IMU supplies the changes.
   - *Effort:* high but CPU-only. About 400 lines of numpy/scipy (sparse GN, arrow solve) plus an uncertainty
     head. It needs no GPU training, so it can be tuned on val.
   - *Compliance:* fixed numerical stage, constants must be declared (742864 §9).
2. **Correct model for world-frame drone IMUs (284 of 337 drone recordings).**
   - *What:* detect them by the gyro noise floor (< 0.003). Integrate accel as world acceleration, rotate into
     body with the sign-flipped integrated gyro, and fit v0, accel bias (+ drift), gyro bias and initial
     rotation to the network's window velocities.
   - *Evidence:* the train/val gap for this class is 16× (slides p.12). Drone is the largest share of our score.
   - *Fit with what we have:* our strap-down features assume a body-frame IMU and are wrong for these
     recordings (inferred).
   - *Effort:* medium, about 150 lines of scipy, per recording, no training. Quick first check: compute the gyro
     noise floor on our train/val/test drones and confirm the split.
3. **Much larger trunk, trained far longer.**
   - *What:* 41.3 M-parameter Conformer at 10 Hz tokens with about 1 M supervised updates. Our model has about
     0.75 M parameters and 16 k updates (200 × 80).
   - *Evidence:* network alone ≈ 0.172 on all 80 val recordings vs our 0.218.
   - *Fit with what we have:* our own runs show steady gains from length (25 → 200 epochs) but none from GRU
     hidden 256. The next lever may be token-level depth/attention rather than GRU width (inferred).
   - *Effort:* high (GPU budget).
4. **Longer contexts at inference with multi-context passes.**
   - *What:* base context 120 s plus 60 s and 240 s passes, stride 30 windows, cosine taper. Ours is 64 s
     chunks, stride 16, Hann.
   - *Evidence:* no ablation given.
   - *Effort:* low for a BiGRU (lengths are free). Try 128 s and whole-trajectory chunks on val.
5. **Use the dense head at inference.**
   - *What:* window = 0.5 × mean of the 10 dense tokens + 0.5 × window head. We train the dense head (weight
     0.5) but discard it at inference.
   - *Evidence:* no ablation given.
   - *Effort:* trivial, val-only check.
6. **Dual-frame input.**
   - *What:* add a gravity-aligned copy of accel and gyro (gravity from a 2 s moving average, shortest-arc
     rotation, no yaw), with a frame gate for world-frame recordings. Fixed per-channel scaling (/9.81, /0.77)
     instead of our global normalization.
   - *Evidence:* no ablation given.
   - *Effort:* low.
7. **Per-axis uncertainty head.**
   - *What:* softplus σ, calibrated NLL, fitted with the trunk frozen. A prerequisite for #1, but also usable as
     a weight in overlap averaging.
   - *Effort:* low.
8. **Output calibration constants.**
   - *What:* global × 1.008 and speed-dependent gain `max(0.995 + 0.0075|v|, 1.008)`. Compatible with URAD's
     × 1.02 and SPARO's low-speed shrink.
   - *Evidence:* no ablation given; constants were tuned on train+val labels.
   - *Effort:* trivial; tune on val.
9. **Platform posterior from register tokens, used only to pick post-processing settings.**
   - *What:* the classifier is trained with the trunk frozen. Our 0.1 CE trains through the shared trunk.
   - *Compliance:* argmax routing on one network's own posterior is allowed (739576 §3). Per-platform smoother
     constants are numeric settings, not separately trained experts (inferred).
   - *Effort:* low.
10. **Rotor-drag speed estimate for body-frame drones.**
    - *What:* speed from 2 Hz low-passed lateral specific force, 3.198 m/s per m/s², with a bias offset for
      quiet sensors.
    - *Evidence:* no ablation; gated by a fitted scale > 1.10.
    - *Effort:* low-medium; drone-specific.
11. **Evaluation practice.**
    - *What:* paired group-bootstrap CIs on val deltas. Group recordings into rigs with label-free descriptors.
      Their proposal: hold out whole rigs (slides p.14), because val shares rigs with train.
    - *Fit with what we have:* our val misses the high-angular-rate drone family entirely.
    - *Effort:* low.
12. **Soft MoE FFNs** in 3 of 12 blocks, token-level content routing.
    - *Evidence:* no ablation given.
    - *Effort:* medium; only relevant if we move to a transformer trunk.
