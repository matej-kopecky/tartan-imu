# 11. CoCEL @POSTECH — private 0.17271

Official organizer ranking: 5 (see [README.md](README.md)). Contacts in the README: Sanghyun Park, Seongjun
Kim (POSTECH). Public 0.25392 (README). The team also asked the forum questions on platform-supervised gating
(737721, "Park, Sanghyun") and on using drone source identity (740089, "SJKim0000").

- **Sources read.** Paths below are relative to `external/winners/11-cocel-postech/`; `src/` means
  `src/genz_imu/`.
  - Package files: `README.md`, `predict.py`, `requirements.txt`.
  - Model and inference: `src/model.py` (whole), `src/encoders.py` (ConvNeXt, norms, pooling),
    `src/infer.py` (whole).
  - `src/train.py`: all 253 CLI flags with their help texts (`:928-2843`), the dev split, include-val, the
    optimizer, the loss assembly (`:4290-4540`) and checkpoint selection (`:4740-4800`).
  - `src/batching.py`: docstring, `ClassSampler`, `_cut_time`, `normaliser`.
  - `src/windows.py`: GT exclusion, raw windows, gravity and rotation caches.
  - Docstrings only: `src/{timescale,noisematch,attitude_scale,attitude_scale2,bandsplit,motion_class,gmm_domain,geometry,align,airio_loader}.py`.
  - `src/challenge/{constants.py, data/trajectory.py, eval/calibrate.py}`.
  - Many comments are in Korean; I read them.
  - Only via flag help: `lds.py`, `tilt.py`, `wavelet.py`.
- **Not available:**
  - No technical report, write-up or experiment log ships in the repo.
  - `CoCEL_POSTECH.pt` is a git-lfs pointer (32,008,927 bytes). It is the only place that stores the run's
    `args`, so **the final flag set cannot be recovered**.
  - The `scripts/` directory is referenced but not shipped: `build_aug_root.py`, `build_bias.py`,
    `train_gravity.py`, `export_gravity.py`, `classify_split.py`, and `eval/make_refined_dataset.py`.
- **External links:** HF https://huggingface.co/pash03023/TartanIMU-CoCEL_POSTECH. No GitHub repo, Kaggle
  write-up or report link is in the repo.

**What is stated about the final entry** (`README.md`; `predict.py:6-11`, `:41-48`, `:81-90`):

- one GenZIMU checkpoint, **7,979,267 parameters**, one weight set;
- "the model infers its own embodiment internally through an **unsupervised gate over three anonymous expert
  heads**". That points to `--moe-heads --experts 3` with the platform CE at 0 (E ≠ 4 requires it,
  `src/train.py:1775` help) and the infomax gate loss (inferred);
- trained on the **raw signal** (`--raw-input`: mean 0, std 1);
- **refit with `--include-val`**;
- submitted with a **plain single read**: no offset TTA, whole trajectory per forward pass;
- "No ensemble, no weight averaging";
- 18 s for the test set on one RTX 5090; bf16 autocast; the md5 reproduces on CUDA only.

Everything below describes the code paths and their defaults. Whether the final used a given option is not
stated unless it is in the list above.

## Input & preprocessing

- **Full 200 Hz per 1-s window**, input shape (B, T, 6, 200).
  - Rationale (`src/windows.py:1-15`): energy above 20 Hz is 42.2 % for drone vs 26.6 % car, 30.1 % dog,
    7.7 % human. The released model's 5× decimation throws that band away.
- **Normalisation:** by default per-channel (x − mean)/std from the train split. The final used none
  (`--raw-input`, `src/train.py:1850`; `predict.py:81-86`). Their note: the default was never compared
  against raw, and a norm layer right after the stem makes it mostly redundant.
- **Gravity is kept.** Optional, IMU-only attitude inputs exist. All of them feed a conditioning slot.
  Final use is not stated.
  - `--ma-branch`: a 0.5 s accelerometer moving average into a second ConvNeXt encoder, fused by
    Linear(2d→d).
  - `--gyro-rot`: the gyro-integrated rotation within each window (midpoint-rule quaternion prefix,
    `src/windows.py:1186-1240`).
  - `--grav-filter`: a Mahony filter (`src/windows.py:1077`).
  - `--grav-net`: a separately trained gravity network. Val error 0.39° car / 0.83° dog / 0.86° drone /
    0.92° human, vs 1.01° / 4.41° / 12.89° / 1.07° for Mahony on dev. Feeding **GT gravity** into that
    slot is worth **−14.5 to −20.6 %** (`src/train.py:2338` help). `predict.py` has no way to attach a
    gravity network, so the final did not use `--grav-net` (inferred).
- **Phase augmentation** `--offset-aug N`: each chunk is read at a random sample offset in [−N, N] and its
  targets are recomputed from 200 Hz `vel_body`. The recommended setting is `--offset-aug 200
  --offset-step 4` (`src/train.py:2206` help). We have the same idea.
- Also available, final use not stated: an accel high-pass, gravity-aligned canonicalisation
  (`src/geometry.py`), Butterworth low-pass, band split, and a WENet wavelet front end.

## Architecture

`src/model.py:1-46`, `:432-1232`, `:1509-1940`.

- **Per-window encoder, one token per second**, selected by `--encoder`:
  - `resnet` (default): `WindowEncoder`. Four ConvBlocks with widths 96-192-288-384, kernels k7/5/5/5,
    stride 2, BatchNorm and a residual conv pair; mean+max pool → Linear → LN; 2.89 M parameters.
  - `convnext`: a 1-D **ConvNeXt-V2**. Stem k7 s2, dims 64-128-192-256, depths 2-2-4-2, depthwise k7,
    GRN, drop-path 0.1, 3 stride-2 transitions → 12–13 steps per window; mean+max pool → Linear(512→d)
    → LN; 2.96 M parameters at d = 384 (`src/encoders.py:889-1100`, `:764-811`).
  - The norm at the 4 downsample sites is switchable (`ln` default; `bn`, `gn`, `in`, `dsbn`, `sdsbn`, …).
    Most later options (MA branch, soft-DSBN, FiLM taps) only work with `convnext`, so the final probably
    used it (inferred).
- **Temporal stack:**
  - 2-layer **bidirectional GRU** (hidden d/2 per direction) → LayerNorm;
  - then a **4-layer pre-norm Transformer** (8 heads, FF 4d, GELU, dropout 0.1) with **no positional
    encoding**. Order comes only from the GRU; alibi, t5 and sin are options (`src/model.py:755-831`).
  - The stack runs over every window of the chunk during training and of the whole trajectory at
    inference.
- **Trajectory descriptor g:** attention pooling with a learned query (8-head MHA + LN) over the transformer
  output (`src/model.py:105-117`, `:852`). It is concatenated to every window token: the head reads
  [c_t ; g] (`src/model.py:1709`).
- **Head:** `VelocityHead` Linear(2d→2d) → GELU → Dropout → Linear(→3) (`src/model.py:360-380`).
- **MoE** (`--moe-heads`): E heads mixed by softmax(platform_head(g)/T). There is **one gate decision per
  chunk or trajectory**, and the mix is soft or hard (`gate_eval`) (`src/model.py:1716-1760`).
  - Soft vs hard was "25 % apart on one run and 0.1 % on another" (`src/infer.py:506-509`).
  - Hard routing was "measured as worse three times" on an earlier line (`--gate-temp` help).
- **Platform handling options:**
  - platform CE on the gate (default weight 0.2);
  - supervised-contrastive loss on g by platform (`--supcon-weight`, default 0.1);
  - head groups ({car,dog}, drone, human);
  - DSBN by platform or by recording source, which needs a label at inference: from the model's own early
    gate it is one model, from another checkpoint it is not (`src/infer.py:9-12`);
  - soft-DSBN;
  - an early `ConvGate` (25,462 parameters, 100 % on the 80 val trajectories);
  - the **unsupervised infomax gate with E anonymous experts** — the final, per `predict.py`.
- **Size:** at the defaults (d = 384, 4 attention layers) my count is ≈ 14.4 M; a code comment says 12.0 M.
  The final 7.98 M therefore used non-default width or depth, which I could not identify (inferred).
- **Per-step mode** (`--per-step`): 12 or 25 tokens per second through the temporal stack, with dense or
  sliding-second supervision. Final use is not stated.

## Targets & losses

- **Window target:** the exact 200-sample mean of `vel_body`.
- **Main loss `macro_ave`** (`src/model.py:1949-2120`): mean ‖e‖ over the supervised windows of each
  platform, then the mean over platforms. Windows are pooled within a platform, so trajectories are weighted
  by length: 0.1328 vs the metric's 0.1381 on val (`src/train.py:158`).
  - The default form `norm` is "the metric exactly".
  - Alternatives: rms, mse, l1, huber (δ 0.1), polar (magnitude + 1 − cos with a speed gate),
    `--loss-balance`, per-axis weights, LDS weights.
- **Auxiliary terms** (assembled at `src/train.py:4509-4607`):
  - platform CE ×0.2 (off with `--experts`);
  - supcon on g ×0.1;
  - gate infomax β·(ln E − H(p̄)) + γ·E[H(p)] (+ router z-loss). γ ramps from negative (keep the gate soft
    early) to positive (commit) (`src/model.py:2121-2178`).
  - Optional: dense per-step terms, a one-second loss at every sub-step alignment, neighbour (prev/next
    window) readouts, Balanced-MSE, rank loss, bias / scale / frequency invariance, gravity auxiliary,
    a centripetal a_y = ω_z·v_x term for car, and distillation from a GT-orientation teacher.
- **ATE20:** nothing in the default loss targets it. The only ATE-aware path is `--select score`, i.e.
  checkpoint selection on the dev TartanIMU score, which is off by default (`src/train.py:2708`).
- **Supervision mask:** rejected-GT windows give no loss but stay in the input as context
  (see "Data quirks handled").
- `--win-frame world` (training only): average the sub-step predictions in the world frame using GT rotation
  before comparing with the label. It targets the drone pose-rotation error (`src/train.py:1634`).

## Training

- **Data split:** dev = 15 % of train trajectories per platform (seed 0), used **only for early stopping**
  (`src/train.py:55-77`). Val is scored but never optimised against. The final adds val
  (`src/train.py:3461-3475`). An earlier line measured "+0.90 %" from folding val in.
- **Samplers:**
  - `ChunkSampler` (trainer default, `--chunk 48 --per-platform 4`).
  - `GridSampler` (`--stride > 0`).
  - `ClassSampler` (`--motion-class`): batch defaults of **10-window chunks** on a stride-2 grid, **28 per
    platform** = 112 chunks (1120 windows) (`src/batching.py:1544-1576`). Comments describe 112-chunk and
    1120-window batches as the usual setting (inferred typical). Every platform is present in every batch.
  - `ClassSampler` balances **motion classes within each platform**, each class's share tempered as
    share^0.5 with at least 2 chunks, and drops near-duplicate still chunks (`src/motion_class.py`):
    - car: turn direction × sign of v_x;
    - dog: direction plus vertical;
    - drone: speed plus vertical;
    - human: speed.
- **Augmentations available.** Final use is not stated.
  - Phase offset (above).
  - **Mirror flips** `x`, `y` (det −1) and the **half-turn** `xy` (det +1). Exact: the gyro follows the
    pseudo-vector rule (`src/train.py:763-767`, `:1823`). Measured with `xy`: car −2.4 %, dog −4.4 %,
    drone **+9.5 %** (worse), so it can be limited per platform.
  - **Exact speed scaling** `--aug-scale k`: only the dynamic accelerometer term is scaled; GT gravity and
    a per-window GT-derived accel bias are removed first and put back after (`src/train.py:1830`).
  - **Time stretch** `--aug-time s > 1`: polyphase resampling, gravity SLERPed from the rotation, bias held
    constant. Not exact, because vibration does not scale (`src/batching.py:1101-1198`).
  - **Exact time reversal** `--reverse-aug p`: acc[::−1], −gyro[::−1], −v[::−1] (`src/train.py:1683`).
    Reversing the input *at inference* costs +240 %, so the model uses the arrow of time.
  - Per-chunk bias.
  - **Offline augmented dataset roots** (`dataset_aug17`, `dataset_aug19`: k-scaled copies `__k080`,
    `__k150`, `__s080`). Copies at a single factor bias the model's sense of speed (k 0.8 only → it reads
    the originals 6.7 % slow; k 1.5 only → 14.2 % fast), hence copy weights exp(−|k−1|/α)
    (`src/train.py:1906`).
  - Drone-only **attitude-consistent scaling**. The new attitude is the one the needed thrust implies, plus
    a drag fit; the measured-minus-model residual is preserved; k is capped so the thrust stays feasible;
    noise level is matched; and phase-surrogate noise prevents memorising the noise fingerprint of the
    24-trajectory UZH set (`src/attitude_scale2.py`, `src/noisematch.py`, `src/bandsplit.py`,
    `src/timescale.py`).
  - **No rotation augmentation.** An earlier line found it "monotonically harmful": dev 0.1346 / 0.1362 /
    0.1411 / 0.1454 at 0 / 10 / 20 / 30° (`src/geometry.py:11`).
- **Optimizer:** AdamW, lr 3e-4, wd 0.05. Linear warm-up for 500 steps, then cosine to 0 over `--steps`
  (default 12,000) (`src/train.py:3747-3752`). Gradient clip 1.0 (`src/train.py:4703`). bf16 autocast.
  Optional `torch.compile` brings a step from 120.6 to 44.0 ms (20k steps ≈ 15 min).
- **Steps:** the code mentions 12k, 20k, 40k and 80k-step runs ("why 80k scored worse than 40k when its AVE
  was better", `src/train.py:4752`). Final: not stated.
- **Checkpoint selection:** on dev every 500 steps. Default criterion `--select drone` = **filtered dev drone
  AVE**, because drone (0.357) is ~3/4 of the macro. The best state_dict is saved. **No EMA or SWA**
  (`src/train.py:4760-4800`).
- **Seeds:** default 0. They quote seed noise of 1.6 % and a project resolution of "~3.5 %".
- **Hardware:** one RTX 5090.

## Inference

`predict.py` → `src/infer.py:346-446`.

- Per trajectory: read the windows at offset 0, x = (imu − 0)/1, run **the whole trajectory in one forward
  pass** (bf16), and take `out["vel"]`. `forward_long` turns cuDNN off above 20k tokens
  (`src/model.py:2388-2410`).
- No chunking, no overlap, no TTA, no post-processing, no EMA/SWA, no ensemble.
- **Implemented but not used in the final:**
  - **7-offset TTA** (`TTA = (−58, −39, −19, 0, 19, 39, 58)` samples, `src/infer.py:36`). "Every held-out
    run preferred it by 1.7–2.7 %"; an earlier line measured +5.0 %. They submitted the plain read because a
    val-refit model cannot choose between the two (`predict.py:44-48`).
  - Chunked readers `--block`, `--slide` (averaging) and `--roll`, written to match the 10-window training
    length (`src/infer.py:248-343`).
- **Length mismatch:** training chunks were ~10 windows (inferred typical), while inference reads up to the
  2,618-window test maximum (from the 7th-place EDA, not this repo) with no positional encoding. They flagged
  it (`--block` help) but submitted the whole-trajectory read.

## Data quirks handled

- **GT cleaning** (`src/windows.py:81-126`, `:201-330`). Excluded windows stay in the input as context.
  - Car: a window is excluded when any sample of their own 0.1 s-baseline velocity exceeds 7 m/s or
    |vz| > 1.5 m/s.
  - `car_val_0008`: 21–22 pose jumps (up to 100 m/s) masked together with their ringing ±1 s.
  - Hand-named ranges, widened by one window each side: `car_val_0007` w30–53, `dog_val_0001` w682–683, and
    **all of `dog_val_0010`**. Feeding the metric its own GT velocity gives ATE20 0.157 there vs a dog median
    of 0.031.
  - Dev and early stopping use the "filtered" numbers. On car the two differ by ~5 %: 31 windows have mean
    error 2.79 vs 0.18 for the rest (`src/train.py:209`).
  - They also built **repaired dataset roots**. `dataset_gt7fix` rebuilds `car_val_0007` 30–53 s from a
    10 s moving average. `dataset_fix` has "corrected segments where GT was synthesised by IMU
    preintegration" (`src/timescale.py` docstring). The final's data root is not stated.
  - `vel_body_processed` (0.1 s-baseline velocity) is a key they added. The official files have only `imu`,
    `ts`, `pos`, `quat`, `vel_body`, `platform_id`, `fs` (checked on our copy).
- **Scoring convention**, calibrated against the published GT-velocity floor: position at the window
  **end**, quaternion at the **mid** sample. GT-velocity ATE20 on val is 0.0998 with end/mid vs 0.3382 with
  end/end (`src/challenge/eval/calibrate.py`). We already do this (`scripts/calibrate_solution.py`).
- **Drone frames:**
  - The gyro rotation axis disagrees with `quat` by **162°** on drone vs 2.5–6.5° elsewhere, "unexplained"
    (`src/train.py:2304`). This is consistent with 7th place's drone-B gyro-z inversion.
  - GT gravity vs the low-passed accelerometer: median 6.22° on drone (p90 35.8°) vs 1.06° on car.
  - GT angular rate vs gyro correlation per axis on drone: 0.25 / 0.12 / 0.84 (`src/train.py:1634`).
  - Handled only through optional training-side options (`--win-frame world`, `--gyro-rot` marked "trust
    on car/dog/human only"). The input sign is not flipped.
- **GT bandwidth:** the pose update rate is ~4.3 Hz while `vel_body` is stored at 200 Hz; 99.3 % of GT
  acceleration energy lies below 2 Hz. They smooth the GT before using it as an augmentation source
  (`src/timescale.py`, `src/attitude_scale2.py`).
- **Drone sources:**
  - UZH-FPV: 24–28 trajectories with **two rigs per flight**. Its motion-acceleration sd is 2.594 vs 1.267
    for the other 309 drone trajectories. `--pair-ids` pairs the two rigs' recordings in a batch, and a
    "two-rig disagreement" metric is tracked: 1.388 → 1.148 in the GN → BN change.
  - EuRoC: `--dsbn-source` splits "EuRoC vs challenge".
  - Constant per-trajectory accel-bias estimates absorbed **IMU–GT mismatch** in 133/337 drone trajectories
    (worst |b| 6.75 m/s²).
- **Dog:** `dog_train_0016` has pose "uncorrelated with its own gyroscope". It and `dog_train_0020` hold
  42.3 % of dog training windows at 40.6 % and 63.9 % stationary. `--drop-ids` exists to remove them
  (`src/train.py:2574`).

## Reported results

- **Leaderboard:** public 0.25392, private 0.17271 (#11; official rank 5). That is better than 7th place on
  public (0.286) and worse on private (0.161).
- Early reference run `exp006_moe_r32`: val 0.34237, public 0.52075. All-zeros on val: 1.01463
  (`src/infer.py:627`).
- **No val or test score for the final** (val is in-sample after the refit), no per-platform numbers, no
  official-service table.
- **Ablations quoted in code comments.** The values are macro AVE in m/s on val or dev, not TartanIMU scores
  (inferred from `evaluate()`'s `macro_ave`). Δ is relative, and negative is better.

| change | result |
|---|---|
| BatchNorm instead of LayerNorm at the 4 downsample sites | 4-platform 0.14030 → 0.13798 (−1.7 %); per-platform experts 0.14076 → 0.13056 (−7.2 %) |
| per-platform specialisation (experts) | +0.3 % under LN, −5.4 % under BN |
| BN also inside the residual blocks | gives back +4.3 % |
| InstanceNorm at all 4 sites vs BN | +11.4 % (car +3.6, dog −0.4, drone +17.6, human +11.3); at the stem only +2.85 % |
| GN → BN on the k-scaled drone data (`dataset_aug19`) | drone val AVE 0.2061 → 0.1148 (−44 %), two-rig disagreement 1.388 → 1.148 |
| blur-pool (anti-aliased stride) on the main stack | drone +7.9 % (worse) |
| flip `xy` augmentation | car −2.4 %, dog −4.4 %, drone +9.5 % |
| neighbour readouts K = 1 | drone −6.2 %, dog −2.2 %, human −0.7 %, car +3.3 % |
| merging two heads | dog +5.6 %, car +3.0 %, macro −0.4 % (within noise) |
| batch grouping by kNN motion similarity | +0.1 % (nothing) |
| context length | 1 window alone = 1.60× the whole-trajectory AVE, 2 windows 1.30×, 10 windows 1.04× |
| offset TTA (7 offsets) | −1.7 to −2.7 % on held-out runs |
| reversing time at inference | +240 % |
| rotation augmentation 0/10/20/30° (earlier line, dev) | 0.1346 / 0.1362 / 0.1411 / 0.1454 |
| best global output rescale | α 1.006–1.046 for a 0.1–1.6 % gain |
| `--chunk-mix` on Air-IO (drone 1-s AVE) | 0.3730 → 0.3130 |

## Compared with our model — ideas we do not have yet

Our model shares their skeleton: a per-second CNN token → BiGRU, BatchNorm in the CNN, macro-style norm loss,
platform CE, random phase offsets. The differences, ranked by likely impact:

1. **GT label cleaning with masked supervision.** Mask car pose jumps (>7 m/s or |vz| > 1.5 on a 0.1 s
   velocity), plus `car_val_0007` w30–53, `car_val_0008`'s ringing, `dog_val_0001` w682–683 and all of
   `dog_val_0010`. Keep them as input; drop them from the loss and from the selection metric.
   - Evidence: ~5 % of car AVE on their val comes from 31 bad windows (error 2.79 vs 0.18). It also makes
     our val numbers less noisy.
   - Effort: easy.
2. **Offset (phase) TTA.** Average 7 reads shifted by ±19/39/58 samples.
   - Evidence: −1.7 to −2.7 % on every held-out run (unused in their final).
   - Effort: easy. We already train with random phase, and it should stack with our overlap averaging.
     Check on val.
3. **Trajectory descriptor g plus attention on top of the GRU.** An attention-pooled summary of the whole
   trajectory, concatenated into every window's head, and a transformer without positional encoding after
   the BiGRU.
   - Evidence: no isolated number. The context ladder (1.60× → 1.04× at 10 windows) says local context
     saturates, so g mainly carries embodiment and calibration (inferred).
   - Effort: medium.
4. **Mirror augmentation**, `xy` half-turn (and `x`, `y` mirrors) restricted to car and dog.
   - Evidence: car −2.4 %, dog −4.4 %; drone +9.5 %, so exclude drone.
   - Effort: easy. Exact transform: acc (−,−,+), gyro (−,−,+), labels (−,−,+).
5. **Larger full-rate per-window encoder.** A 1-D ConvNeXt-V2 with ~3 M parameters vs our 158K CNN.
   - Evidence: no direct ablation against a small encoder. Their whole model is 7.98 M; ours is a 158K CNN
     plus a hidden-128 BiGRU. The 7th place also points to capacity (W128 → W192 helped on val and
     private).
   - Effort: medium.
6. **MoE velocity heads gated per trajectory by g.** 3 anonymous experts with the infomax gate, or
   platform-labelled experts with CE.
   - Evidence: −5.4 % from specialisation when the encoder uses BN (we do). There is no number for the
     unsupervised version.
   - Effort: medium. Allowed per the 737721 ruling.
7. **Motion-class-balanced sampling within platforms** (share^0.5; classes by turn, direction, vertical,
   speed).
   - Evidence: no number for `ClassSampler` itself. The kNN-grouping variant, which does not change the
     marginal, did nothing (+0.1 %).
   - Effort: medium.
8. **Exact speed-scaling and time-reversal augmentation**, with gravity and bias separated using GT
   quaternions. If used, draw several k with weights exp(−|k−1|/α).
   - Evidence: single-k copies shift the model's speed estimate (−6.7 % / +14.2 %). No end-to-end number
     survives in the code.
   - Effort: medium. The drone attitude-consistent version is hard, and its scripts are not shipped.
9. **IMU-only gravity network as a conditioning input.**
   - Evidence: GT gravity in that slot is worth −14.5 to −20.6 %. Their network reaches 0.4–0.9°.
   - Effort: hard (two-stage training), and the final did not use it (inferred).

Known negatives worth respecting:

- rotation augmentation (harmful at every angle they tried);
- InstanceNorm (+11.4 %);
- anti-aliased striding on the main branch (drone +7.9 %);
- hard expert routing (worse three times);
- global output rescaling (≤ 1.6 %; it pays only where predictions are shrunk).
