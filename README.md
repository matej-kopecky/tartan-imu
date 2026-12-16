# TartanIMU: one model, four bodies, inertial odometry from raw IMU

Velocity estimation from a raw 6-axis IMU for a car, a legged robot dog, a drone and a walking human, with a
**single network and one set of weights**. Built for the Kaggle
[TartanIMU Challenge: Multi-Platform Inertial Odometry](https://www.kaggle.com/competitions/tartan-imu-challenge-iros2026)
(IROS 2026 workshop). I started after the deadline, so every result here is a *late submission*: Kaggle scores it
on the hidden test set but does not rank it.

**Result: private score 0.1580, which would place 7th of 132 teams** (organizers' baseline 0.456, 10th place
0.171, 1st place 0.123; lower is better).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/progress-dark.png">
  <img alt="Private-leaderboard score of each late submission: from 0.434 with a per-window CNN to 0.158 with context, physics features and physics post-processing; the organizers' baseline is 0.456, 10th place 0.171, 1st place 0.123." src="docs/img/progress-light.png">
</picture>

## The task

Input: 1-second windows (200 samples at 200 Hz) of raw accelerometer + gyroscope data, gravity included, from
whole recordings. Output: the mean velocity of each window in the sensor's body frame. The test set does not say
which platform a recording comes from, and the rules ask for one unified model. The score mixes the per-window
velocity error (AVE) with the position drift after integrating the predictions over ~20 m (ATE), averaged over
the four platforms. Drones dominate it: their flights range from slow hovering to 8 m/s racing, and some of their
IMUs report in a world frame rather than the body frame.

## Approach

```mermaid
flowchart LR
    A["raw IMU<br/>200 Hz, 6 ch"] --> B["per-window features<br/>gravity direction,<br/>strap-down integrals"]
    B --> C["1D-CNN window encoder<br/>4 tokens per second"]
    C --> D["2-layer BiGRU<br/>over 32-64 s of context<br/>+ FiLM conditioning"]
    D --> E["velocity heads<br/>1 Hz + 10 Hz"]
    E --> F["physics post-processing<br/>world-law fits + learned gate,<br/>rotor-drag smoother"]
    F --> G["window velocity"]
```

- **Context over the whole recording.** A per-window CNN alone scores 0.434; letting a bidirectional GRU read a
  minute of the same recording (with randomly shifted window cuts) takes it to 0.325, the single largest gain. Inference averages overlapping
  64-s chunks and shifted window grids (test-time augmentation).
- **Physics as input, not just as a loss.** Each window also gets the gravity direction and strap-down integrals
  of the IMU in body and world frames, so the network does not have to learn rigid-body kinematics from scratch.
- **Augmentation that respects the physics.** Time warping of drone flights (0.8-2x) rescales angular rate,
  linear acceleration and velocity consistently while gravity stays fixed; random sub-window cut phases; sampling
  that weights recordings the way the metric does.
- **Physics after the network.** Rigid world-law fits over 16-s chunks (start velocity, drift, start attitude by
  orthogonal Procrustes) are mixed with the network output by a small learned gate (-0.008 on the private
  score). A rotor-drag smoother published by the 6th-place team helps the fast drone flights.
- **One model, 775 K parameters**, trained 600 epochs on one A10G GPU in 10.5 minutes.

## Engineering

- **GPU training on [Modal](https://modal.com)** with a small launcher (`modal_gpu/timu_modal.py`) that runs
  several configurations per job and syncs results to a volume.
- **Profiling-driven speed-up: 62 minutes (T4, first version) → 10.5 minutes (A10G) per training run** at equal
  accuracy (TF32, cuDNN autotuning, fused AdamW, removing every host-device sync from the step, larger chunk
  batches with a retuned learning rate).
  Mixed precision and a Transformer instead of the GRU were measured and rejected (the GRU is latency-bound).
- **A byte-exact local copy of the leaderboard metric** (`src/timu/official_metric.py`), so every experiment
  is scored on validation exactly like Kaggle scores the test set, with per-platform breakdowns.
- **85 logged experiments** (`experiments/README.md`), each with configuration, validation score and verdict;
  ideas are tested on two seeds when the expected effect is close to seed noise (~0.004).

## Findings worth sharing

Several of the most useful results were negative, and the notes (`docs/NOTES.md`) keep the evidence:

- **Validation can leak through repeated flights.** Some drone trajectories were flown several times inside one
  data split but never across splits. Cross-validation by recording made a learned correction look like a
  -0.007 gain; grouping near-repeats into the same fold showed it was zero. A label-free check (test predictions
  against train/val ground truth) confirmed that the test set shares no trajectories with train or val.
- **Some error is information-limited, not a modelling failure.** One slow drone family is predicted at about
  half its real speed. From the IMU alone, the velocity change over one second is as uncertain as the change
  itself (signal-to-noise ~1), and the network's shrinkage matches the optimal estimate at that noise level. No
  architecture in 80 runs and no physics step moved it, so the work stopped there.
- **Validation gains do not always reach the test set.** A per-recording physics estimator improved validation
  by 0.003 on three different networks, improved the public test score (0.284 → 0.278), and left the private
  score unchanged.

## How it was built

I directed the work and made the decisions; most of the code was written with an AI coding agent
([Claude Code](https://claude.com/claude-code)), and larger design questions were cross-checked with models
from other labs (OpenAI GPT, Google Gemini) before spending GPU time. `CLAUDE.md` is the agent's working guide
for this repository (rules, layout, workflow), and the notes credit ideas that came from those reviews.

## Reproduce

```bash
uv sync                                         # Python 3.12, CPU PyTorch for local work
scripts/download_data.sh                        # competition data -> data/raw (accept the rules on Kaggle first)
scripts/clone_external.sh                       # organizers' baseline, scoring Space, model card -> external/
uv run python scripts/train_window.py --name window_cnn_aux --aux 0.1   # encoder init, 20 epochs, CPU
uv run python scripts/train_context.py --name run1 --init experiments/window_cnn_aux \
    --shift --dense 0.5 --traj-uniform --phys-world --grav --L 32 --infer-L 64 --dropout 0.3 --wd 0.1 \
    --warp-p 0.5 --warp-min 0.8 --warp-max 2.0 --film --tokens 4 --chunks 128 --lr 4e-3 --epochs 600
uv run python scripts/physics_readout.py --val-run experiments/run1   # physics post-processing on val
```

Training the context model wants a GPU; on Modal: `modal run --detach modal_gpu/timu_modal.py --runs "run1:<flags>"`.

## Repository layout

```
src/timu/           data loading, features, augmentation, physics fits and estimator, local metric
scripts/            training (train_window.py, train_context.py), post-processing, evaluation, submission
scripts/diag/       diagnostics behind the findings above
modal_gpu/          Modal launcher
tests/              unit tests (uv run pytest)
docs/NOTES.md       working notes: what was tried, with numbers
docs/winners/       my analysis of the top-10 solutions (with links to their code)
docs/discussions/   digest of the competition forum (links to the threads)
experiments/        experiment log (run outputs are not tracked)
submissions/        every submitted CSV and the submission log
```

## Credits and licence

- Data and task: the TartanIMU Challenge organizers (Kaggle, IROS 2026). The data is not included; download it
  from Kaggle under the competition rules.
- `src/timu/official_metric.py` reproduces the organizers' published scoring code.
- The rotor-drag smoother is the 6th-place solution by thisray
  ([Hugging Face](https://huggingface.co/gn01697933/tartanimu-iros2026-unified-model), CC BY-NC 4.0). It is
  not included here; `scripts/rotor_drag_*.py` import it from a local checkout under `external/winners/`.
- Everything else in this repository: MIT licence (`LICENSE`).
