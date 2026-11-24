# 8. Bharath Shankar — private 0.16906

Solo entrant (not in the official organizer top 10). Ranked Kaggle submission 56320418 (`ad_dgate1_trainval`):
public 0.31780, private 0.16906; organisers' full-test tool (all 89 sequences) 0.23790 (macro AVE 0.1975 m/s,
ATE20 0.599 m). Public rank 16 at the close; the private half is the easier one (the two sprint sequences are
entirely public, `EXPERIMENTS.md:499`).

- **Sources read** (repo root `external/winners/08-bharath-shankar/`, cloned from
  https://huggingface.co/BShankar1080/tartanimu-iros2026): `README.md`, `config.json` (every `train.py` argument of
  the ranked run), `report.tex` (the source of `report.pdf`; the PDF itself is a git-lfs pointer), `EXPERIMENTS.md`
  (full experiment log, ~185 runs), `figs/fig_results.pdf`, `predict.py`, `imu/model.py`, `imu/data.py`,
  `imu/infer.py`, `imu/metric.py`, `requirements*.txt`.
- **Not available:** `train.py` (the loss, optimiser and noise/bias/rotation augmentation code) lives in the private
  GitHub repo https://github.com/BharathSShankar/tartanimu-iros2026 (commit `83a79a8`); training details below come
  from `config.json` and the report. `model.pt` is a git-lfs pointer.

## Input & preprocessing

- Raw 200 Hz, 6 channels, gravity kept, no resampling (the released baseline used 40 Hz). Per-channel z-score with
  the training-set mean/std over all samples (`imu/data.py:116-122`, `imu/model.py:360`).
- Per-window mean and std of the normalised channels (12 numbers) are concatenated to the encoder embedding
  (`imu/model.py:373-377`).
- Physics features only in the heads: window-mean specific force ā/g, "drag magnitude"
  sqrt(max(|f̄|²−g², 0))/g, its square root, |ω̄| (`imu/model.py:505-509`).
- No strap-down/gyro integration in the ranked model. Tried and dropped: gyro-integrated window-midpoint frame,
  gravity-aligned chunk frame, complementary-filter gravity, closed-form drag/centripetal estimators, 1-s strap-down
  propagation (2-5× worse than the network) (`report.tex:185`, `:193`, `:196`; `EXPERIMENTS.md:116-128`).

## Architecture

5.2 M parameters (4.9 M without the drone gate, 3.8 M without the expert layer) (`report.tex:95`).

- **Window encoder** (per second, like ours): stem conv7 6→64 + BN + GELU, then 4 residual stages
  64→64 (s1), 64→128 (s2), 128→256 (s2), 256→256 (s2), kernel 5, BatchNorm, GELU, 200→25 samples; mean+max pool →
  Linear to D = 256 (`imu/model.py:9-47`; `config.json` width 64, depth 1, D 256).
- **Context**: 2-layer BiGRU, hidden 256, dropout 0.3, at 1 Hz over the windows of a chunk (`imu/model.py:143-147`,
  `:388-394`). Trained on 32-window chunks; inference on 64-window chunks.
- **Prototype-routed experts** (MosaicIMU-style): chunk-mean GRU feature → Linear 64 → softmax(−‖z − p_k‖²/τ) over
  4 learned prototypes (τ learned) → mixes 4 zero-initialised residual MLPs (512→256→512) added to the GRU features;
  one routing vector per chunk; gate not label-supervised (`imu/model.py:161-170`, `:398-405`; `w_gate 0`).
- **Heads** (all summed into v):
  - MLP head 512→256→3 (`imu/model.py:171`, `:406`);
  - **context-gated linear "drag-law" term** v += M(h)·(ā/g − c(h)), with a 3×3 matrix M and offset c per window
    produced by an MLP on the GRU features (zero-initialised) (`imu/model.py:206-213`, `:464-488`; `head lin`,
    `drag_feat 0`);
  - **drone gate**: sigmoid(MLP(h)) per window, trained with BCE against "is drone" (weight 0.1), scaling a
    zero-initialised residual MLP that sees h plus the 6 physics features (`imu/model.py:199-205`, `:504-510`;
    `dgate 1`, `w_dgate 0.1`). Gating the linear term itself by the drone gate (`dgate 2`) hurt cars (val 0.2046 vs
    0.1981, `EXPERIMENTS.md:187`).
- Platform handling: only the internal drone gate and the unsupervised experts; no platform input at inference.

## Targets & losses

- Window targets recomputed for any sample offset as the mean of 200 Hz `vel_body` via a cumulative sum
  (`imu/data.py:106-108`); orientation at the window midpoint for metrics (`:111-113`).
- Loss: mean Euclidean velocity error per valid window (= AVE), weight 1, plus drone-gate BCE 0.1
  (`report.tex:136`). `w_exp 0.3`, `w_aux 0.1` are in the config, meaning not stated (train.py not public).
- Nothing aimed at ATE20 in the ranked model: the multi-horizon world-frame drift loss (horizons 4/16/64 windows,
  GT orientation) was neutral to −0.005 on val and worse on the full test, so `w_disp 0` (`report.tex:136`, `:171`,
  `:194`). Dense 10-bin sub-window supervision: 0.2011 vs 0.2042, noise (`EXPERIMENTS.md:108`).

## Training

- Data: train+val for the ranked model (8000 steps); every decision was made on train-only runs scored on val.
- Sampling (`imu/data.py:181-284`): platform uniform (25 % each), trajectory-uniform within platform
  (`traj_uniform`), chunks of L = 32 consecutive windows starting at a **random sample offset** (targets recomputed
  exactly), trajectories shorter than 8 windows dropped (sampler default `min_windows=8`).
- **Physics-valid time-warp** (`imu/data.py:152-178`): with p = 0.7 the chunk is replayed at speed factor
  s ~ U(0.7, 2.0): IMU linearly resampled at s× rate, gyro × s, non-gravity specific force × s² with gravity in
  the body frame taken from the GT quaternion (g_b unchanged), velocity labels × s.
- Other augmentation (in train.py): per-chunk constant bias accel 0.05 m/s², gyro 0.005 rad/s; white noise
  0.02 / 0.002; rotation up to 5° (`config.json` `rot_deg 5`; the report says "no rotation augmentation", meaning
  no 15-30° rotation; removing the residual 5° was a tie, `EXPERIMENTS.md:303`).
- Optimiser: AdamW lr 1e-3, betas 0.9/0.98, weight decay 0.1, dropout 0.3, 200 warm-up steps then cosine to 0,
  **batch 128 chunks × 32 windows (4096 windows/step)**, bf16 autocast, grad clip 1.0, 8000 steps, seed 0; about
  25 min (0.4 GPU-h) on one RTX PRO 4500 32 GB. ~90 GPU-h over 185 runs in total (`report.tex:56`, `:156`).
- Seed choice: six seeds of the final recipe; the ranked one is the best of six **on the organisers' full-test
  scorer** (0.2379, 0.2464, 0.2435, 0.2399, 0.2488, 0.2557) — disclosed selection on aggregate test scores
  (`report.tex:156`). Seed spread on the test (0.018) is as large as any architecture effect they measured.

## Inference

- Chunks of 64 windows with overlap 16 (stride 32); each window takes the prediction of the chunk where it is most
  central (hard crop, no blending) (`imu/infer.py:12-37`). Val 0.2174 vs 0.2203 for whole-trajectory inference;
  chunk 64 and 128 identical per platform (`report.tex:162`, `EXPERIMENTS.md:220`).
- fp32 (`predict.py:33`, `:40`). No TTA, no EMA/SWA/soups, no ensemble, no smoothing, no output scaling.
- Post-processing tried and rejected: 3-window smoothing 0.20 → 0.34, zero-phase EMA 0.307, offset-averaged chunks
  no gain, zero-velocity gate no change, quiescent-window bias removal 0.1960 → 0.1995 (`EXPERIMENTS.md:104`,
  `:178`, `:225`).

## Data quirks handled

- Nothing explicit in the model for drone-B gyro sign or IMU time offsets. Reflection (mirror) augmentation hurt
  (0.2127, "drone cues are chiral", `EXPERIMENTS.md:228`).
- Provenance analysis (`report.tex:190-197`): drone split = UZH-FPV (16 GT flights, each recorded by two IMU rigs →
  twin sequences of identical length), EuRoC (11), Blackbird (~1.5 h of 10 h) + 2 unidentified clusters. Test
  sprints test_0028/test_0055 are one UZH-FPV flight (peak 20.7 m/s) on two rigs, from a sensor absent from training
  (fingerprints: quantisation step, at-rest |f|). No test/train duplicates (cross-correlation). Only 2 of 80 val
  files are time-adjacent to training files. Public UZH-FPV/Blackbird ground truth for test flights deliberately not
  used.
- A "20-degree-mount" drone: a pooled drag law does not transfer between its flights and the network predicts ~0
  for it (`EXPERIMENTS.md:57`).
- External RATM racing-drone data (with per-flight IMU/mocap offsets up to 72 ms) tried and rejected: full test
  0.2502 vs 0.2379 (`report.tex:198`).

## Reported results

Val = train-only runs on the released val split with the official scorer, the same split and scorer as ours.

| step in the selection chain | val (train-only) | full test (train+val) | public | private |
|---|---|---|---|---|
| ResNet + BiGRU, L=128, AVE loss (`c_nodisp`, 4k steps) | 0.2568 | — | 0.40943 (train-only); 0.40208 (train+val) | — |
| + linear drag head (`m_linhead`, 6k steps) | 0.2423 | — | 0.37799 (`v_linhead_trainval`) | — |
| + L=32, dropout 0.3, wd 0.1, traj-uniform (`aa`/`bb`) | 0.2110 (chunk-64 inference) | 0.27025 | 0.36413 | — |
| + time-warp 0.7-2.0 (`hh`/`ll`) | 0.2042 | 0.25159 | 0.33375 | — |
| + 4 prototype experts (`oo`) | 0.1985 (3 seeds mean 0.201) | 0.24378 | 0.32419 | — |
| **+ drone gate (`ad`, ranked)** | 0.1981 (0.1960 chunk-64) | **0.23790** | **0.31780** | **0.16906** |
| same, B256 × 16k steps | 0.1845 | 0.23942 | 0.32839 | **0.15953** |
| same, B384 × 12k steps | 0.1863 (10k) | 0.24055 | 0.32810 | 0.16149 |

Ablations (val, train-only unless noted; seed noise ±0.005):
- Context: per-window model 0.3764 vs BiGRU 0.2617 (−0.12). TCN 0.3725, Transformer 0.3186 (and 0.3211 at L=32).
- Training chunk length L (with the lin head): 8 → 0.3758 (0.2332 with chunk-16 inference), 16 → 0.2288,
  **32 → 0.2203 (0.2174 chunk-64 inference)**, 64 → 0.2380, 128 → 0.2423; without the lin head 256 → 0.2672 vs
  128 → 0.2568. Explanation: long chunks let the BiGRU memorise flights (train AVE
  0.03-0.07 vs val 0.10-0.47).
- Regularisation dropout 0.3 + wd 0.1: −0.008; trajectory-uniform sampling: −0.007.
- Time-warp: 0.8-1.5 (p 0.5) 0.2002, 0.7-2.0 (p 0.7) 0.2042, 0.7-2.5/3.0 worse. Full test (train-only) 0.29487 →
  0.27031; wide beat narrow on the full test by 0.006 (train+val 0.2516 vs 0.2577). Predicted/true speed on val
  drone flights sped up 2×: 0.58 → 0.91; fixed test_0036/0029/0037 (AVE 2.6/2.4/2.2 → 1.2/1.7/1.6). Did not move
  the held-out-fast-vehicle speed ratio (0.69 → 0.69) nor the two sprints (~5 m/s AVE).
- Rotation augmentation 15°/30°: +0.010/+0.035 val, public 0.383 → 0.402. Yaw-about-gravity: 0.2316/0.2243.
- Size: width ×2 (8.9 M) 0.2034, depth ×3 0.2054, 4 GRU layers 0.2116, 30 M model 0.2106, 0.96 M model ≈ 3.8 M
  (pre-warp). LR 5e-4 0.2104, 2e-3 0.2129. Vector Huber 0.2177 (worse than plain Euclidean).
- Training budget: val improves monotonically with sampled chunks and steps (B128×6k 0.1981 → B256×12k 0.1833,
  plateau at 16k); worse on the full test/public (fast UZH sequences), better on private (table above).
- 4-way label-supervised platform gate: best val 0.1977 but full test 0.2476. Fast-flight gate: detects sprints
  (0.8-0.9) but their speed stays ~4.1 vs 7.6 m/s true. Galilean "wind" boost with rotor drag: only change that
  moved the unseen-vehicle speed ratio (0.71 → 0.77) but val 0.207-0.349.
- Neutral: noise/bias/gain/smoothing aug, band-gain, quantisation, lever-arm, gravity head, ω×f channels,
  |a|,|ω| channels, source-balanced sampling, window dropout, skip around the GRU, Laplace NLL, 40 % drone sampling,
  drone-only 60-window chunks, multiplicative gain, vehicle fingerprint conditioning, gradient-boosted residual
  corrector (`EXPERIMENTS.md:291-424`, `report.tex:167-203`).
- Per-platform: train/val AVE gap car 0.04/0.12, dog 0.04/0.10, drone 0.07/0.47, human 0.05/0.10 (early model);
  ranked model val drone AVE 0.301 (ours 0.388); full test drone AVE 0.560, car ATE20 0.325; drone ≈ 64 % of the
  test score (day-2 model, `EXPERIMENTS.md:69`).

## Compared with our model — ideas we do not have yet

Their model is the closest to ours of all winners: per-second 1-D ResNet with mean+max pooling, 2-layer BiGRU over
1-s tokens, Euclidean loss, platform/trajectory-uniform sampling, random sample-offset targets. Their train-only val
is directly comparable: 0.198 vs our 0.218, but their private is 0.169 vs our 0.237 (train+val), so most of the gap
is on test-only behaviour (fast flights, unseen speeds) rather than on val (inferred).

1. **Physics-valid time-warp augmentation** (p 0.7, s ~ U(0.7, 2.0); gyro × s, non-gravity accel × s², labels × s,
   gravity from the GT quaternion). The one change that moved the test: −0.025 full test (train-only), −0.019
   train+val, public −0.030, val only −0.007, and it removed the network's speed saturation (2×-warped val ratio
   0.58 → 0.91). AxisTilted2 (5th) found the same augmentation +1.6 % worse on their OOF, so test it on val and
   with their warped-val ratio diagnostic. Effort: low-medium; our sampler already recomputes labels from 200 Hz
   `vel_body` for phase shifts. Add resampling, compute the strap-down features from the warped IMU and the dense
   sub-step targets from the warped velocity.
2. **Context-gated linear drag-law head** v += M(h)(ā/g − c(h)). Val 0.2532 (8k steps without it) → 0.2423 (6k
   steps with it), drone AVE 0.465 → 0.431; public (train+val, L128) 0.402 → 0.378. Effort: very low (one MLP producing 12 numbers per window, zero-init).
3. **Shorter training chunks: L = 32 instead of our 64**, inference chunks 64 at stride 32. Val 0.2380 (L64) →
   0.2203 (L32), consistent across their sweep. Effort: trivial (`--L 32`). Check that our chunk-mean gravity in the
   strap-down features still works on 32-s chunks.
4. **Stronger regularisation: dropout 0.3, weight decay 0.1** (our trainer defaults: dropout 0.1, wd 1e-4,
   `scripts/train_context.py:39`). −0.008 val. Effort: trivial.
5. **More sampled windows per run.** Ranked run: 8000 steps × 128 × 32 = 32.8 M windows; their B256 × 16k (131 M)
   gave private 0.1595 vs 0.1691. Ours: 16,000 steps × 16 × 64 = 16.4 M (inferred from 200 epochs × 80 steps).
   Our own 400-epoch run gave only −0.003, so pair this with ideas 1-4 (their gain from budget appeared only on the
   warp recipe, `EXPERIMENTS.md:401-404`). Effort: compute only.
6. **Label-supervised drone gate on a physics-fed residual pathway**: val tie, full test −0.006. We already train a
   platform head (CE 0.1); add sigmoid(drone) × residual MLP([h, ā/g, drag, √drag, |ω̄|]). Do not gate the main
   linear term (hurt cars). Effort: low.
7. **Prototype-routed residual experts** (4, per-chunk routing, unsupervised): val tie (mean 0.201 vs 0.2042),
   full test −0.008. Effort: low-medium.
8. **Validation diagnostics we can use legally**: (a) speed up val drone flights ×1.3/1.6/2.0 with the warp and
   measure predicted/true speed; (b) hold out the 8 fastest training flights. Their val had only 4 fast flights and
   missed what decided the test; we must not use the organisers' test scorer as they did. Effort: low.
9. Wider encoder (64-128-256-256, D 256) and GRU hidden 256 (5.2 M vs our ~0.7 M (inferred)): their own evidence
   says capacity is not the lever, and our hidden-256 run gave −0.001. Low priority.

Their negative results that touch our current recipe: dense sub-window supervision was noise (we use a dense aux
head, weight 0.5); drift loss neutral; strap-down/gravity-frame physics features neutral (we use 15 strap-down
features — worth an ablation); rotation augmentation harmful (we already skip it); temporal smoothing harmful.
