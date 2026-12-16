<div align="center">

# One network, four bodies

**Velocity from a raw IMU for a car, a robot dog, a drone and a walking person, with one set of weights.**<br>
Kaggle [TartanIMU Challenge](https://www.kaggle.com/competitions/tartan-imu-challenge-iros2026) (IROS 2026 workshop)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.svg">
  <img alt="Four top-down paths, one per platform: the path integrated from the network's predicted velocity follows the ground-truth path closely. Car: 1,047 m in 34 minutes, 3.3 m RMS error. Robot dog: 1,088 m in 28 minutes, 2.4 m. Drone: 251 m in 1 minute, 1.7 m. Person walking: 674 m in 22 minutes, 3.9 m." src="docs/img/hero-light.svg" width="100%">
</picture>

<sub>The longest validation recording of each platform, held out from training. The violet path is the network's
velocity for each second, integrated with ground-truth orientation as the competition metric does, and aligned once
over the whole recording. Error is the RMS distance between the two paths; the percentage is of the distance
travelled.</sub>

</div>

## Result

| | Private score (lower is better) |
|:--|--:|
| 1st place | 0.123 |
| **This model** | **0.155**, would place **4th of 132** |
| 10th place | 0.171 |
| Organizers' baseline | 0.456 |

I joined after the deadline, so this is a late submission: Kaggle scores it on the hidden test set but does not
rank it.

- **One network of 1.9 M parameters** for four very different bodies. The test set does not say which body a
  recording comes from.
- **From 0.434 to 0.155 in eleven measured steps**, each one a scored submission ([below](#what-each-idea-bought)).
- **Training runs went from 62 to 10.5 minutes** after profiling (a T4 to A10G move plus code changes). The final model, with its wider encoder, takes about an hour.
- **Two negative results with evidence**: a validation leak caught before it reached a submission, and an error
  source shown to sit at the information limit of the sensor.

## The problem

An IMU measures acceleration and rotation rate. Integrating it twice gives position in theory, but sensor errors
grow with every integration, so pure dead reckoning drifts away within seconds. The task: from 1-second windows of
raw 6-axis IMU data (200 samples, gravity included), predict each window's mean velocity in the sensor's own frame.
The score combines the per-window velocity error with the drift of the path rebuilt from those velocities over
about 20 m, averaged over the four platforms.

The bodies move very differently. The robot dog's trot hammers the accelerometer, a walking person's sensor sways
with every step, the car rolls smoothly, and the drones range from slow hovering to 8 m/s racing laps. Some drone
recordings report their IMU in a world frame rather than the body frame. Drones dominate the error.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/architecture-dark.svg">
  <img alt="Model diagram along the time axis of one recording: raw IMU cut into 1-second windows; a window encoder turns each window into 4 tokens; a bidirectional GRU reads 32 to 64 seconds of the recording in both directions; velocity heads output each window's velocity; physics post-processing mixes the network with rigid world-frame motion fits." src="docs/img/architecture-light.svg" width="100%">
</picture>

<sub>Real data: 7 seconds of the robot dog's IMU, and the network's predicted velocity for those windows as the dog
stops and starts again.</sub>

- **Context is the biggest lever.** One window alone is ambiguous: moving at constant velocity and standing still
  look the same to an accelerometer. A bidirectional GRU that reads a minute of the same recording cut the score by
  a quarter in one step.
- **A wide window encoder.** A dilated 1D CNN (64 to 192 channels, 1.2 M parameters) turns each window into 4
  tokens. It is trained on single windows first, then fine-tuned inside the full model. Replacing a 145 K-parameter
  encoder with it gained 0.011 on validation, on both seeds and on every platform.
- **Physics as input.** Each window carries its gravity direction and strap-down integrals in the body and world
  frames, so the network does not have to rediscover rigid-body kinematics.
- **Augmentation that respects physics.** Drone flights are time-warped by 0.8 to 2x, which scales angular rate,
  linear acceleration and velocity consistently while gravity stays fixed. Window cuts are shifted at random, and
  recordings are sampled by their weight in the metric.
- **Physics after the network.** Rigid world-frame motion fits over 16-second chunks are mixed with the network
  output by a small learned gate. A smoother published by the 6th-place team, which includes a rotor-drag model,
  is applied to the fast drone flights that a raw-IMU switch picks out.
- **Test-time augmentation.** Predictions are averaged over overlapping 64-second chunks and shifted window grids.

## What each idea bought

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/ladder-dark.svg">
  <img alt="Private-leaderboard score after each idea, from 0.434 for a per-window CNN down to 0.155. The biggest steps: bidirectional GRU over 64 s (minus 0.109), world-frame features with gravity and drone time warp (minus 0.045), longer GPU training (minus 0.036)." src="docs/img/ladder-light.svg" width="100%">
</picture>

Every bar is a scored late submission, so each step is measured on the hidden test set, not only on validation.
The full trail of 93 experiments, including the ones that did not work, is in
[`experiments/README.md`](experiments/README.md) and [`docs/NOTES.md`](docs/NOTES.md).

## Findings

**Validation can leak through repeated flights.** Some drone routes were flown several times within one data
split, never across splits. Under cross-validation by recording, a learned correction looked like a 0.007 gain.
With repeated flights kept in the same fold, the gain was zero, so it never shipped. A label-free check (test
predictions against every train and validation ground truth) confirmed that test shares no routes with them.

**Some error is the sensor's limit, not the model's.** One slow drone family is predicted at about half its true
speed. From the IMU alone, the velocity change over one second is as uncertain as the change itself (signal to
noise about 1), and at that noise level halving is what the optimal estimate does. About 80 earlier runs and a
dedicated physics estimator all stayed in the same band, so I stopped there instead of tuning further.

**Validation gains do not always transfer.** A per-recording physics estimator improved validation by 0.003 on
three different networks and the public test score from 0.284 to 0.278, but left the private score unchanged.
The wider encoder kept about a quarter of its 0.011 validation gain on the private test set, while the public
score improved by 0.033.

**Self-supervised pre-training helped only on its own.** Pre-training the encoder to fill in hidden stretches of
the IMU signal, without labels, made it a better stand-alone window model (0.359 to 0.332). Inside the full model
it did no better than training the encoder from scratch, and plain supervised pre-training won.

## Engineering

- **GPU training on [Modal](https://modal.com)**: a small launcher (`modal_gpu/timu_modal.py`) runs several
  configurations per job and syncs results to a volume.
- **Profiling-driven speed-up**: TF32, cuDNN autotuning, fused AdamW, no host-device sync inside the training step,
  and larger chunk batches with a retuned learning rate. Mixed precision did not help (the GRU is latency-bound),
  and a Transformer in place of the GRU was 1.5x faster per step but less accurate.
- **A byte-exact copy of the leaderboard metric** (`src/timu/official_metric.py`), so validation is scored exactly
  like the test set, with a per-platform breakdown.
- **Seed noise is about 0.004**, so ideas with a smaller expected effect are checked on two seeds.

## How this was built

I set the direction, chose the experiments and judged the results. Most of the code was written by an AI coding
agent ([Claude Code](https://claude.com/claude-code)) working to that direction, and larger design questions were
cross-checked with models from other labs (OpenAI, Google) before spending GPU time. [`CLAUDE.md`](CLAUDE.md) is
the agent's working guide for this repository, and the notes credit ideas that came from those reviews.

<details>
<summary><b>Reproduce</b></summary>

```bash
uv sync                          # Python 3.12, CPU PyTorch for local work
scripts/download_data.sh         # competition data -> data/raw (accept the rules on Kaggle first)
scripts/clone_external.sh        # organizers' baseline code and metric -> external/
uv run python scripts/train_window.py --name win_dil --arch dilated --aux 0.1 --device cuda  # encoder init
uv run python scripts/train_context.py --name run1 --enc-arch dilated --init experiments/win_dil \
    --shift --dense 0.5 --traj-uniform --phys-world --grav --L 32 --infer-L 64 --dropout 0.3 --wd 0.1 \
    --warp-p 0.5 --warp-min 0.8 --warp-max 2.0 --film --tokens 4 --chunks 128 --lr 4e-3 --epochs 600
uv run python scripts/physics_readout.py --val-run experiments/run1     # physics post-processing on val
uv run python scripts/make_readme_figures.py                            # the figures in this README
```

The context model wants a GPU. On Modal: `modal run --detach modal_gpu/timu_modal.py --runs "run1:<flags>"`.

</details>

<details>
<summary><b>Repository layout</b></summary>

```
src/timu/           data loading, features, augmentation, physics fits and estimator, local metric
scripts/            training, post-processing, evaluation, submission, figures
scripts/diag/       diagnostics behind the findings above
modal_gpu/          Modal launcher
tests/              unit tests (uv run pytest)
docs/NOTES.md       working notes: what was tried, with numbers
docs/winners/       my analysis of the top-10 solutions, with links to their code
docs/discussions/   digest of the competition forum, with links to the threads
experiments/        experiment log (run outputs are not tracked)
submissions/        every submitted CSV and the submission log
```

</details>

## Credits and licence

- Data and task: the TartanIMU Challenge organizers (Kaggle, IROS 2026). The data is not included; download it
  from Kaggle under the competition rules.
- `src/timu/official_metric.py` reproduces the organizers' published scoring code.
- The drone smoother is the 6th-place solution by thisray
  ([Hugging Face](https://huggingface.co/gn01697933/tartanimu-iros2026-unified-model), CC BY-NC 4.0). It is not
  included here; `scripts/rotor_drag_*.py` import it from a local checkout under `external/winners/`.
- Everything else: MIT licence ([`LICENSE`](LICENSE)).
