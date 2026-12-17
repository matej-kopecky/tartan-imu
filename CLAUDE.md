# TartanIMU Challenge (Kaggle, IROS 2026) — workspace

Personal project, public repo (agent rule: no claude.ai Artifacts or Docs, local files only). Kaggle slug
`tartan-imu-challenge-iros2026`. Private workspace notes (hardware, billing, accounts): `CLAUDE.local.md` (gitignored).

## Status

- **The competition closed 2026-09-20 23:55 UTC.** We work post-deadline: Kaggle late submissions
  get a public/private score but no ranking; the workshop eligibility steps (form, report, HF repo)
  no longer apply. Final private LB: #1 0.1234, #10 ~0.171, organizers' baseline 0.456 (public 0.637).
- Max 5 submissions/day. Log every submission in `submissions/LOG.md` (`scripts/submit.sh` does it).

## Task in one paragraph

From a 1.0 s window (200 frames @ 200 Hz) of raw 6-axis IMU `[ax ay az gx gy gz]` (body frame, SI,
gravity retained) predict the window's mean **body-frame velocity** `(vx, vy, vz)`. Four platforms
— car / dog / drone / human — and the test set is platform-anonymized. Windows are non-overlapping:
window k = `imu[k*200:(k+1)*200]`; whole trajectories are given, so past/future context is available.
**Read `docs/NOTES.md` first, then `docs/winners/README.md`** (how the top 10 solved it, ranked ideas)
and `docs/discussions/DIGEST.md` (host rulings, data quirks).

Score (lower is better) = `0.6·AVE/0.7356384388 + 0.4·ATE20/3.1160277267`, each component
macro-averaged over the 4 platforms (window → trajectory → platform → mean of 4).
AVE = mean ‖v_pred − v_gt‖. ATE20 = integrate predictions with GT orientation over ~20 m GT-path
segments, SE(3) Umeyama align (no scale), RMS error. Full text: `docs/competition/evaluation.md`.

## Rules we keep (even post-deadline)

- **One unified model, one set of weights** for all four platforms. No inferring the platform of
  test windows to route to separately trained experts. Internal adaptation (MoE / gating inside one
  network) is allowed.
- **Raw IMU only at inference.** GT pos/quat/vel are training labels only.
- **Never touch test labels.** In particular never download the organizers' scoring dataset
  (`Tartan-IMU/IROS-Tartan-IMU-Challenge-test-solution`, referenced in
  `external/scoring-space/app.py`) or use the HF scoring Space on test — that is label leakage.
- **Train on the released train/val only.** The host ruled out any parameter influenced by data
  outside train/val (a pretrained NormWear checkpoint was rejected, frozen or fine-tuned; 737628).
  The released TartanIMU weights and other teams' public checkpoints are allowed if declared, but
  they were trained on train+val, so val is no longer held out for anything initialised from them.
- **No prediction ensembles of separately trained networks** (742864 §2). Checkpoint averaging,
  EMA, SWA, model soups and TTA (overlapping chunks, shifted grids) are fine.
- Temporal context within one trajectory is allowed in both directions with no limit (739861);
  never mix windows across trajectories.
- Inference should fit the host re-execution budget: single GPU ≤16 GB, ≤2 h, no internet.

## Layout

```
src/timu/data.py            loaders: load_index(split), load_traj, load_windows(split) -> (X[n,200,6], idx)
src/timu/metric.py          local scorer on val: build_solution / load_solution / score_detailed
src/timu/official_metric.py byte-exact leaderboard scorer (md5 8ed438823effaa14b69bbd8806e876bd) — do not edit
scripts/download_data.sh    data -> data/raw (needs rules accepted on kaggle.com)
scripts/calibrate_solution.py  choose per-window solution convention, print val reference scores
scripts/submit.sh           validate + submit + log a CSV
scripts/fetch_discussions.py   refresh docs/discussions/ (run with the kaggle tool's python)
scripts/clone_external.sh   re-create external/
docs/competition/           overview, data, evaluation, rules pages (local copies, gitignored; fetched 2026-11-23)
docs/discussions/           DIGEST.md + index with links (tracked); the 16 thread copies are local, gitignored
docs/NOTES.md               working notes: findings, ideas, what was tried
experiments/README.md       experiment log (val score per run); run outputs in experiments/<name>/ (gitignored)
submissions/                every CSV sent to Kaggle + LOG.md
external/                   gitignored clones: TartanIMU (baseline code + starter), scoring-space, hf-model
data/                       gitignored: raw/ (competition files), processed/ (caches)
```

## Workflow

- Env: `uv sync`; run things with `uv run python ...`. Python 3.12, **CPU-only torch** (this
  machine has no NVIDIA GPU: AMD iGPU, 12 cores, 30 GB RAM). For GPU training use Modal (below),
  Kaggle Notebooks as a fallback.
- Validate on **val** with `timu.metric` (official scorer + our per-window solution table). The val
  numbers are not normalized to all-zeros = 1.0 (the constants are test-set properties); compare runs
  against each other and against the val all-zeros / baseline references from
  `scripts/calibrate_solution.py`. Always look at the per-platform table: drone dominates the error.
- **GPU, preferred: Modal** (~2 GPU jobs at once). Data is in the
  Volume `timu-data` (`raw/`). From the repo root:
  `modal run --detach modal_gpu/timu_modal.py --runs "name:train_context.py args;..."` (defaults = the
  batch in DEFAULT_RUNS), progress `modal app logs tartan-imu`, results
  `modal volume get timu-data experiments/<run> experiments/`. Starts in ~1 min. A10G first (L4 fallback). Standard recipe flags:
  `--shift --dense 0.5 --traj-uniform --phys-world --grav --L 32 --infer-L 64 --dropout 0.3 --wd 0.1 --warp-p 0.5
  --warp-min 0.8 --warp-max 2.0 --film --tokens 4 --chunks 128 --lr 4e-3 --epochs 600` (~0.96 s/epoch, ~10.5 min on an
  A10G with the default 8 cores / 7 workers; host speed varies by up to ~25 %; `TIMU_GPU=A10G` forbids the L4 fallback for timing runs;
  add `--no-extras` for exploratory runs, `--train-on-val` for submission twins). `--group-size 2`
  runs two configs on one GPU (3 workers each; at 32 chunks 13 % cheaper per run, 1.5x slower each).
  **Best model since 2026-12-16:** the standard recipe plus `--enc-arch dilated --init experiments/dil_win_aux`
  (encoder init from `train_window.py --arch dilated --aux 0.1 --device cuda`; ship it with
  `TIMU_INITS=dil_win_aux`), ~5.7 s/epoch (6.8 with --train-on-val), ~1 h per 600 epochs.
  **Cost:** ~$1.50 per container-hour (A10G $1.10 + 8 CPUs + memory, Modal billing report 2026-12-16), so ~$1.45
  per 600-epoch dilated run, ~$1.70 for its train+val twin.
  **The launcher spawns the runs and exits** (since 2026-12-17), so a laptop shutdown cannot stop them; it refuses
  to start without `--detach`. Follow with `modal app list`; reports come from the Volume. `--wait` keeps the old
  attached mode, whose runs die with the client (a shutdown lost two 1200-epoch runs on 2026-12-16).
- Kaggle GPU (fallback; the free queue has taken 35 min to 3.5 h to start): edit `RUNS` in `kaggle_gpu/kernel/run.py`, then `kaggle_gpu/build_code_dataset.sh version`
  (uploads src/, scripts/ and the encoder init as the private dataset `matjkopeck/tartan-imu-code`) and
  `kaggle kernels push -p kaggle_gpu/kernel`. Results: `kaggle kernels output matjkopeck/tartan-imu-gpu-runs
  -p build/gpu-out` (experiments/<run>/ with log, report, val_pred, test_submission).
  Push with `--accelerator NvidiaTeslaT4` (2x T4, 4 CPUs; `run.py` puts one run on each GPU). Smoke-test a new
  setup with `EPOCHS = "3"` first. Measured 2026-12-17 (queue started at once): the dilated model at 1200 epochs
  took 6.5 h (train only) and 9.4 h (train+val) in fp32, ~4x slower than the A10G; sessions stop at 12 h.
- Record every run (config, val score, per-platform AVE/ATE20) in `experiments/README.md`.
- Before a late submission: train on train+val only after the recipe is fixed on val.
