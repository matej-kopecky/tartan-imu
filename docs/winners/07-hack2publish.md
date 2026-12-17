# 7. Hack2Publish — private 0.16141

Official organizer ranking: 6 (see [README.md](README.md)). Team: Md. Hamid Hosen, Md Esfer Abdus Sami,
Md. Foysal Emon Shanto, Kahakashan Ashraf. Ranked entry = Kaggle submission 56402554 (`final_kaggle_w_uni`):
public 0.28609, private 0.16141, official full-test service 0.21903. Second selected entry 56332266
(`final_v4_160`): public 0.28696, private 0.16625, full-test 0.22189.

- **Sources read.** Paths below are relative to `external/winners/07-hack2publish-github/`; `hf/` means
  `external/winners/07-hack2publish-hf/`.
  - Docs: `README.md`, `docs/kaggle_writeup.md` (= forum post 742640),
    `docs/report/main.tex` + `tables_official.tex` + `tables_sequences.tex`. These are the sources of
    `docs/Hack2Publish_TartanIMU_report.pdf`: same md5 as `docs/report/main.pdf`, and spot-checked with
    pdftotext. Also `docs/paper/main.tex` (the 5-page paper draft PDF), `analysis/summary.md`, and the
    figure legend of `docs/report/figures/val_curves.pdf`.
  - Code: `src/{model,train,predict,common,breakdown,score_official}.py`.
  - Configs and results: `models/configs/*.json`, `models/checkpoints/MANIFEST.json`,
    `results/official_scores/*.json`.
  - Kaggle kernel: `release/kaggle_kernel/tartanimu_final.py`. It is a base64 copy of `src/`. I decoded it
    and diffed it against `src/`: identical apart from paths.
  - Analysis CSVs: `analysis/drone_frames.csv`, `docs/report/figures/val_per_traj_v7.csv`.
  - Notebook: `notebooks/tartanimu_colab_experiments.ipynb` (saved without outputs).
  - Slides: `presentation.html` (numbers only).
  - HF package: `hf/README.md`, `hf/infer.py`, `hf/model.py`. `hf/model.py` is the same as `src/model.py`.
  - Skipped: plot-only PDFs and PNGs, the zips (copies of the above), and the weights (git-lfs pointers).
- **External links:**
  - GitHub: https://github.com/hamidhosen42/TartanIMU-Challenge-Multi-Platform-Inertial-Odometry
    (training commit `a9a5384`)
  - HF: https://huggingface.co/mdhamidhosen/tartanimu-unified-hosen42
  - Kaggle writeup: https://www.kaggle.com/w/114686 (DOI 10.34740/KAGGLE/W/114686)
  - Private Kaggle kernel `hosen42/tartanimu-final-w-uni`
  - Our copy of the forum post: `docs/discussions/742640-…md`

## Input & preprocessing

- 200 Hz raw 6-axis, read exactly as windowed by the organizers. No resampling, filtering, bias correction or
  calibration, at training or test time (`docs/report/main.tex:118-123`).
- **Fixed scaling, no mean subtraction:** acc ÷ 3 m/s², gyro ÷ 0.4 rad/s (`src/model.py:23`, `:114`). Gravity
  stays in the signal as the only tilt cue, and zero-mean scaling keeps rotation augmentation exact.
- Unit of work: a chunk of T = 16 consecutive windows = 3200 × 6 samples (`src/model.py:21`).
- **Strap-down "physics" features** (`--physics 1` in all final configs; parameter-free, `src/model.py:49-77`).
  1. Take 10-sample means (20 Hz). Compute per-token rotations `Exp(ω·0.05 s)` and their prefix product
     (Hillis-Steele parallel scan), giving `R_t`: body(t) → body(chunk start).
  2. Rotate the accelerometer into the chunk-start frame. Its **chunk mean** is the gravity estimate.
  3. Subtract gravity, cumsum·dt to a velocity change, and rotate everything back to the current body frame.
  4. Outputs: `a_dyn/3`, `g_b/9.81`, `dv/3` (9 channels).

  This is computed **twice, once with ω_z and once with −ω_z**, because one drone source has gyro z inverted
  (`src/model.py:116-118`). The 18 channels go through Conv1×1(18→W) → GELU → Conv1×1(W→W) and are added to
  the stem tokens (`src/model.py:86-87`). Integration restarts at every chunk start.

## Architecture

`IMUNet`, `src/model.py:80-137`.

- **Stem:** Conv1d(6→W/2, k9, s2) → GN(8) → GELU → Conv1d(W/2→W, k11, s5) → GN → GELU. This gives 20 Hz
  tokens, 320 per chunk.
- **8 residual TCN blocks:** GroupNorm(8) → depthwise conv k5 with dilations 1,2,4,8,16,32,1,2 → pointwise
  MLP W→3W→W with GELU and dropout 0.1. Receptive field ≈ 13 s (`src/model.py:26-34`, `:91-92`).
- **Learned absolute positional embedding** (4096 × W table, first 320 rows used), then
  `nn.TransformerEncoder`: pre-norm, 4 heads, FF 3W, GELU, dropout 0.1, over all 320 tokens
  (`src/model.py:93-95`, `:121`). Bidirectional; no causal masking anywhere.
- **Head per token:** LN → Linear(W,128) → GELU → Linear(128,3) gives a dense 20 Hz body velocity. The
  window prediction is the mean of its 20 tokens (`src/model.py:96`, `:135-137`).
- **Platform:** a 4-way auxiliary classifier reads [attention-pooled; mean-pooled] tokens through LN → 64 → 4
  (`src/model.py:97-98`, `:123-125`). It is used only for the training loss (CE 0.05). There is no platform
  input, gating, MoE or routing.
- **Sizes:**
  - Ranked model: W = 192, 3 transformer layers, 3.9 M parameters (report). My count from the code is
    ≈ 3.98 M, of which ≈ 0.79 M is the mostly unused 4096-row positional table (inferred).
  - Secondary model: W = 128, 2 layers, 1.8 M.
- **Not in the final:** an optional per-chunk **lag head** (`--lag`). It shifts the dense output fractionally
  by up to ±2 tokens (±100 ms) and is supervised with lags measured by cross-correlating |gyro| and the
  |GT angular rate| (`src/model.py:99-111`, `:127-129`; `src/train.py:59-69`). Off in the final.

## Targets & losses

`src/train.py:162-165`, `:206-214`.

- Targets: window = mean of `vel_body` over its 200 samples. Dense = 10-sample means at 20 Hz
  (`src/train.py:79-80`).
- **L = L_win + 0.5·L_dense + 0.2·L_drift + 0.05·L_plat** (+ 0.5·L_lag if `--lag`).
  - L_win and L_dense are a **vector Huber** on ‖v̂ − v‖ with β = 0.25 m/s, masked over padded windows.
  - **L_drift** = mean over t = 1..16 of ‖Σ_{k≤t}(v̂_k − v_k)‖ / √t. It is the cumulative window error
    inside the chunk, in the **body frame** (not rotated to world). Aimed at ATE20.
  - L_plat = platform cross-entropy.
- The weights were "set by hand at the start and never tuned" (`docs/report/main.tex:160-161`). There is no
  ablation of the drift term or of Huber vs L2.

## Training

- **Sampling** (`src/train.py:89-106`):
  1. Pick a platform uniformly (`--plat-probs 0.25,…`).
  2. Pick a trajectory within it: uniformly (`--traj-uniform 1`, ranked entry), or in proportion to length
     with the racing-drone source ×4 (`--boost-a 4`, secondary entry).
  3. Pick a random chunk start.

  Trajectories shorter than 16 windows are edge-padded (last sample repeated) and the padded windows are
  masked out of the loss.
- **Augmentation**, per chunk on the GPU (`src/train.py:109-159`):
  - **Time dilation** (`--dilate 1.3`). Draw s ~ logU(1/1.3, 1.3) and cut round(3200·s) source samples at a
    random **sample** offset. Linearly interpolate (`np.interp`, no anti-alias filter) to 3200 samples. Then
    acc = g_b + s²·(a − g_b), with g_b taken from the GT quaternion; gyro × s; velocity labels × s
    (`src/train.py:83-85`, `:109-118`). Sensor bias is not separated, so it gets scaled by s² too.
    - It is applied only when the trajectory has ≥ 4161 samples (≥ 21 windows); otherwise the chunk is
      cut on the window grid.
    - Because the cut starts at an arbitrary sample, this branch is also a **sub-second phase-shift
      augmentation** with exact labels (inferred from code; the docs do not mention it).
  - **"Re-mounting" rotation:** uniform random axis, angle U(0, 15°), or U(0, 45°) for drone chunks. The same
    rotation is applied to acc, gyro, window labels and dense labels (`src/train.py:129-149`).
  - **Sensor errors:** per-chunk, per-axis scale 1 + N(0, 0.02) on acc and gyro; bias N(0, 0.15 m/s²) and
    N(0, 0.02 rad/s); white noise 0.05 m/s² and 0.004 rad/s (`src/train.py:150-152`).
  - Not in the final: vibration-amplitude augmentation (`--vib`) and dropping drone source B
    (`--drop-source-b`).
- **Optimizer:** AdamW (β 0.9/0.99, wd 0.02). OneCycleLR with peak 1.5e-3, `pct_start` 0.08,
  `div_factor` 20, `final_div_factor` 200 (`src/train.py:192-194`). PyTorch's OneCycle also cycles β1
  between 0.85 and 0.95 by default (inferred). Gradient clip 2.0 (`src/train.py:216`).
- **Batch and schedule:** 64 chunks × 16 s per step, 250 steps per epoch.
  - Selection runs: 30–60 epochs on train only, scored on val every 2–4 epochs.
  - Final: **160 epochs on train+val** = 40,000 steps ≈ 41 M window-seconds seen. Fixed schedule, no early
    stopping, no checkpoint picking.
- **Weight averaging:** EMA with decay 0.998 and warm-up min(0.998, (1+n)/(10+n)) (`src/train.py:218-221`).
  Then **SWA = plain running mean of the EMA weights at the end of each epoch ≥ 140**: 21 snapshots
  (`src/train.py:232-236`; `models/checkpoints/MANIFEST.json`).
- **Final config** (`models/configs/final_kaggle_w_uni.json`): width 192, ctx_layers 3, chunk 16, physics 1,
  dilate 1.3, rot 15/45, traj_uniform 1, boost_a 1, swa_from 140, seed 0, lr 1.5e-3, wd 0.02.
- **Seeds:** seed 0 everywhere; every reported score is a single run.
- **Compute:**
  - Ranked checkpoint: Kaggle T4, 3.6 h.
  - Selection runs: Apple M5 laptop GPU, 2–3 min per epoch.
  - Colab notebook: one 60-epoch run takes ~15 min on an A100, ~45 min on an L4.

## Inference

`src/model.py:141-170`; `hf/infer.py`.

- Per trajectory, slide 16-window chunks with a **stride of 2 windows**, so each window is covered by 8 chunks.
- Weight each chunk's window outputs by a Hann window w = 0.5 − 0.5·cos(2π(i+0.5)/16) **+ 0.05 floor**, then
  take the weighted average.
- Trajectories shorter than 16 windows are edge-padded and the padding is discarded. Trajectories are never
  concatenated.
- No TTA, no ensemble, no scaling, smoothing or clipping. TF32 is off for determinism.
- Runtime: 26 s on a T4 for the 89-trajectory test set, 30 min on a 10-core CPU.
- Weight averaging is EMA + SWA only (training side).
- **Ensembles were tried but not ranked:** averaging 2–4 runs gave val 0.2171 and public 0.354 (vs 0.363).
  `ens3` scored private 0.2146 vs 0.2199 for the single `full` model (`README.md:80-84`).

## Data quirks handled

- **Drone-B gyro z inverted** (GT yaw rate = −ω_z, R² 0.97). Handled only through the both-sign strap-down
  features (`src/model.py:116-118`). The raw input is not corrected.
- **Drone-B accelerometer is not a rotation of the GT specific force** (R² at 2 Hz is negative; an
  unconstrained 3×3 fit gives axis gains 0.6–2.1). Not handled: they "could not canonicalise it"
  (`docs/report/main.tex:295-301`, `:330-332`).
- **`analysis/drone_frames.csv`** gives, per trajectory, the best signed axis permutation vs GT. The code that
  produced it is not in the repo. My tally:
  - gyro is identity in all 52 drone-A trajectories;
  - gyro contains −z in 282/285 drone-B trajectories;
  - the best acc permutation is non-identity in 32/52 drone-A trajectories (mostly `+x−y+z`, all fast
    flights) and in 236/285 drone-B ones.

  The drone-A accelerometer result does not fully match the report's "identity conventions" claim
  (discrepancy inferred; the method behind the CSV is unknown).
- **Racing drone, "drone-A"** (`drone_train_0000–0042`, `drone_val_0000–0008`, ~30 min of data):
  - Each flight was recorded by two IMUs, one level and one pitched ≈ 45° (e.g. `drone_val_0005`/`0006`).
  - IMU→GT time offsets are ≈ −10 ms for one IMU and −40…−70 ms for the other.
  - After time and rotation alignment, the two recordings' labels still disagree by 0.15–0.9 m/s.
  - About a quarter of the test drone trajectories are of this type.
  - Tried: the lag head (no gain), 45° drone rotation plus 4× oversampling (drone-A AVE 0.674 → 0.676).
    Otherwise not handled.
- Some **dog trajectories** have 40–150 ms offsets. Not handled ("cost little").
- **Hover drift:** on the slowest drone-B sequences, AVE ≈ the standard deviation of their own GT velocity,
  i.e. the model predicts the mean.
- **Fast cars:** the 25 val windows above 3 m/s have 3–4 m/s errors, out of the training range
  (`docs/report/main.tex:325-332`).
- No GT cleaning, no exclusions, no time-offset correction.

## Reported results

**Val ablations.** Organizers' scorer, trained on train only; source `docs/report/main.tex:203-245`,
`docs/kaggle_writeup.md:119-150`. The run names are from the `val_curves.pdf` legend.

| change | val | Δ |
|---|---|---|
| per-window 1-D ResNet (starter-kernel style) | ≈0.30 | — |
| **v1:** 16 s context + dense output + overlap averaging, W128/2L, 30 ep | **0.2247** | −0.08 |
| 32 s context + wider trunk instead (30 ep) | 0.2293 | worse (confounded) |
| BiGRU instead of transformer | "same accuracy", 3× slower | 0 |
| **v3:** + drone aug (45° drone rotation, 4× drone-A, time dilation); the strap-down features are in the v4 recipe, but not stated whether they were added here | 0.2233 | −0.0014 (drone-A 0.674 → 0.676) |
| **v4:** v3 at 60 ep instead of 30 | **0.2030** | −0.020 (drone-B AVE 0.328 → 0.271, car 0.129 → 0.117, human 0.085 → 0.073) |
| **v7:** v4 + uniform per-trajectory sampling | **0.1982** | −0.005 |
| **v6:** v4 with wider trunk (W192, 3 layers) instead | 0.1987 | −0.004, "spread evenly over platforms" |
| drone sampling share 40 % instead | 0.2013 | worse |
| vibration-amplitude aug instead | 0.2065 | worse |
| strap-down features on their own | "no measurable gain" | 0 |
| learned time-shift head | "worse" at equal epochs (paper table) | + |
| rotation TTA / 3-window smoothing / inference stride 1 vs 4 | 0.2246 vs 0.2247 / ATE worse on every platform / identical | 0 |
| 2–4-run prediction ensemble (not ranked) | 0.2171 | — |

The ranked combination (wide + uniform sampling) **was never validated as a 60-epoch train-only run**
(`docs/report/main.tex:225-227`).

**Per-source val AVE (m/s) of v7.** From `docs/report/figures/val_per_traj_v7.csv`, mean over trajectories:

| car (12) | dog (13) | drone-A (9) | drone-B (39) | human (7) |
|---|---|---|---|---|
| 0.113 | 0.084 | **0.641** | 0.267 | 0.074 |

**Leaderboard** (`README.md:75-96`). "Val" is the val score of the train-only recipe run.

| submission | val | public | private |
|---|---|---|---|
| v1, train only, 30 ep | 0.2247 | 0.378 | 0.2373 |
| `full`: v1 on train+val | — | 0.3625 | 0.2199 |
| `ens3`: v1 + v2 + full (not ranked) | 0.2171 | 0.3592 | 0.2146 |
| `full_long`: 60 ep, EMA + SWA | — | 0.3466 | 0.2077 |
| `final_v4`: physics + drone aug, train+val, 100 ep | — | 0.2975 | 0.1738 |
| `final_v4_160` (entry #2) | 0.2030 | 0.2870 | 0.1663 |
| `final_v6_160` / `final_colab`: wide, 160 / 240 ep | 0.1987 | 0.2893 / 0.2897 | 0.1589 / **0.1544** (would have been 4th) |
| `final_n_uni_160`: v4 + uniform sampling | 0.1982 | 0.2978 | 0.1677 |
| `final_w_uni_160`: wide + uniform, laptop | — | 0.2876 | 0.1560 |
| **`final_kaggle_w_uni`: same recipe, Kaggle T4 (ranked)** | — | **0.2861** | **0.1614** |

- **Run-to-run noise:** the same recipe on two GPUs scored public 0.2870 vs 0.3052. The ranked recipe
  scored private 0.1614 on the T4 vs 0.1560 on the laptop.
- **Width on private:** all four wide-trunk runs (0.154–0.161) beat every narrow run (0.166–0.174).
- **Official full test** (89 sequences; `results/official_scores/final_kaggle_w_uni.json`): 0.21903,
  AVE 0.180, ATE20 0.563, RTE@5s 0.868. The organizers' baseline on the same service is 0.538.

  | platform | AVE (m/s) | ATE20 (m) | share of score |
  |---|---|---|---|
  | car | 0.071 | 0.369 | 12.0 % |
  | human | 0.053 | 0.490 | 12.1 % |
  | dog | 0.074 | 0.358 | 12.1 % |
  | **drone** | **0.522** | **1.037** | **63.8 %** |

- The secondary model scores 0.22189 on the same service (drone AVE 0.518, ATE20 1.065).
- Per sequence, median AVE is 0.173. The worst five sequences are drone at 0.66–2.90 m/s
  (`docs/report/tables_sequences.tex`).
- **Generalisation:** val 0.198, full test 0.219, public split 0.286 (the baseline's gap is similar: 0.538 vs
  0.637). They attribute the public gap to the short racing-drone clips under per-trajectory averaging.
- **Oracle analysis** (`analysis/summary.md`), val error in m/s:

  | predictor | car | dog | drone | human |
  |---|---|---|---|---|
  | lag-1 autocorrelation (not an error) | 0.85 | 0.78 | 0.21 | 0.56 |
  | zero | 0.594 | 0.497 | 1.556 | 0.263 |
  | copy previous window's GT | 0.279 | 0.219 | 1.371 | 0.210 |
  | average of both neighbours' GT | 0.198 | 0.153 | 0.939 | 0.168 |

## Compared with our model — ideas we do not have yet

Ours: val 0.218 (train only), private 0.237 (train+val). That is about their v1 level: val 0.2247, private
0.2373. Ranked by likely impact:

1. **More capacity at 20 Hz token resolution, a longer schedule, and EMA + SWA, as one package.**
   - Evidence:
     - 30 → 60 epochs: val 0.2233 → 0.2030.
     - Public tracked schedule length: 0.3625 (30 ep) → 0.3466 (60) → 0.2975 (100) → 0.2870 (160).
     - Private: 0.2199 (full, 30 ep) → 0.2077 (60 ep, EMA + SWA) → 0.1663 (160 ep) → 0.1589 (wide)
       → 0.1544 (wide, 240 ep).
     - W128 → W192 helped on val (0.2030 → 0.1987) and on private (wide 0.154–0.161 vs narrow
       0.166–0.174).
   - Their scale: ~2 M parameters in the conv/TCN trunk vs our 158K CNN. 40k steps × 64 chunks × 16 s
     ≈ 41 M window-seconds vs our 16k × 16 × 64 s ≈ 16 M.
   - Caveat: our own 400-epoch run gave only −0.003 and GRU hidden 256 gave nothing (commit `c924494`). So the
     lever is probably the **encoder** capacity plus augmentation that keeps a long schedule from
     overfitting, not epochs alone (inferred).
   - Effort: medium (bigger encoder; ~3–4 h T4 per final run).
2. **Physically exact augmentation:**
   - time dilation s ∈ [1/1.3, 1.3] using GT gravity (acc_dyn × s², ω × s, v × s), which also randomises
     the sub-second phase;
   - sensor-mount rotation (15°, 45° for drone) applied to IMU and labels;
   - per-chunk acc/gyro scale ±2 %, bias 0.15 / 0.02, white noise.

   - Evidence: only the drone package was isolated (−0.0014 at 30 ep). Rotation, bias and noise were in from
     v1. Counter-evidence: 11th place found rotation augmentation monotonically harmful (dev 0.1346 →
     0.1454 for 0 → 30°, see `11-cocel-postech.md`). Try dilation plus bias/noise first, rotation separately.
   - Effort: easy. We have quaternions. Rotate the raw signal before our global normalisation, or the
     rotation is not exact.
3. **Drift loss**, 0.2·mean_t ‖Σ_{k≤t} e_k‖/√t over the chunk in the body frame. Aimed at ATE20, which is
   40 % of the score.
   - Evidence: none isolated.
   - Effort: easy, a few lines in our loss. With 64-window chunks the cumulative norm grows, so re-tune the
     weight.
4. **EMA (0.998) + SWA over the last 20 epochs.**
   - Evidence: confounded with 30 → 60 epochs (private 0.2199 → 0.2077).
   - Effort: easy; allowed by the rules.
5. **Vector Huber (β = 0.25 m/s)** instead of the plain mean Euclidean norm, for the window and dense terms.
   - Evidence: none.
   - Effort: easy.
6. **Strap-down features under both gyro-z sign hypotheses.** We compute ours once.
   - Evidence: their features gave "no measurable gain" overall.
   - Effort: easy, since our feature code exists.
7. **Dense 20 Hz targets and a transformer over 320 tokens with learned positions**, instead of 10
   sub-steps and a BiGRU at 1 Hz.
   - Evidence: BiGRU ≈ transformer in their hands. Their 16 s context beat 32 s at 30 epochs (0.2247 vs
     0.2293, confounded with width). Our 64 s context may be longer than needed.
   - Effort: medium-hard (a rewrite). Low priority.

Not worth copying:

- denser inference overlap (stride 1 vs 4 identical; we already average with a Hann weight);
- the learned lag head, rotation TTA, 3-window smoothing, vibration augmentation, a 40 % drone share;
- platform-uniform plus trajectory-uniform sampling: we already have it.
