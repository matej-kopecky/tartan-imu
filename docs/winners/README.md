# Winning solutions

Collected 2026-11-24. Per-team summaries in this folder (written by reading agents from the code, reports and
slides; numbers quoted from the teams' own material); the cloned repos (no weights) are in `external/winners/`
(gitignored, re-fetch commands at the bottom). Synthesis below.

## Rankings

The Kaggle private leaderboard was provisional. The organizers published an official top 10 on 2026-09-27 at
https://superodometry.com/imuchallenge ("report quality was weighed alongside the leaderboard"); no scores,
no disqualifications or held-out-check results were published.

| Kaggle private | Team | Score | Official | Summary | Local material |
|---|---|---|---|---|---|
| 1 | Marco | 0.12340 | 1 | [01-marco.md](01-marco.md) | `01-marco/` (inference + weights only), `01-marco-drive/Marco_IMU_Challenge_talk.pdf` |
| 2 | Team - SPARO (Inha Univ.) | 0.14733 | 2 | [02-sparo.md](02-sparo.md) | `02-sparo/` |
| 3 | MobilityAI | 0.15088 | — | [03-mobilityai.md](03-mobilityai.md) | `03-mobilityai/` |
| 4 | Haozhe Zhou (CMU) | 0.15694 | 3 | [04-haozhe-zhou.md](04-haozhe-zhou.md) | `04-haozhe-zhou/` |
| 5 | AxisTilted2 | 0.15720 | 4 | [05-axistilted2.md](05-axistilted2.md) | `05-axistilted2/` |
| 6 | thisray (public #1, 0.20074) | 0.15769 | 7 | [06-thisray.md](06-thisray.md) | `06-thisray/` |
| 7 | Hack2Publish | 0.16141 | 6 | [07-hack2publish.md](07-hack2publish.md) | `07-hack2publish-github/`, `07-hack2publish-hf/` |
| 8 | Bharath Shankar | 0.16906 | — | [08-bharath-shankar.md](08-bharath-shankar.md) | `08-bharath-shankar/` |
| 9 | NavTide | 0.17033 | — | not published (no repo found on HF or GitHub) | — |
| 10 | ByeByeHelloHaHaHa | 0.17099 | — | not published (last submission 2026-08-23) | — |
| 11 | CoCEL @POSTECH | 0.17271 | 5 | [11-cocel-postech.md](11-cocel-postech.md) | `11-cocel-postech/` |
| 17 | ENIO (Univ. of Michigan) | 0.19015 | 8 | [off08-enio.md](off08-enio.md) | `off08-enio/` |
| 20 | Lexxxxx (Tunghai Univ.) | 0.19912 | 9 | [off09-lexxxxx.md](off09-lexxxxx.md) | `off09-lexxxxx-github/`, `off09-lexxxxx-hf/` |
| 31 | ilytix | 0.22676 | 10 | [off10-ilytix.md](off10-ilytix.md) | `off10-ilytix/` |

For reference, ours (late submissions): best private 0.237 (train+val), would rank 38/132.

## What the winners do that we don't (synthesis)

Our state for reference: per-second CNN (158K) + BiGRU over 64-s chunks, dense sub-step head, 15 strap-down
features, phase shifts, 200 epochs; val 0.218 train-only, **private 0.237** train+val (rank 38). Comparable
train-only val numbers of others on the same split: Bharath 0.198, Lexxxxx 0.175-0.182, SPARO 0.203-0.207,
Marco network-only ~0.172, ilytix 0.225.

**The gap is mostly on test, not val.** Val has almost no fast drone flights; test drones are ~2x more dynamic.
Several changes barely move val but move test a lot (ilytix gravity channels: val -0.006, public -0.065; Bharath
time-warp: val -0.007, full test -0.025). Judge those on a fast-drone check, not val alone (see "Validation").

### Tier 1: strong, multi-team evidence

| # | Idea | Who (evidence) | Effort for us |
|---|---|---|---|
| 1 | **Most drone IMUs are world-frame**: accel = a_world + g·e_z, gyro = diag(1,-1,-1)·ω_world, for ~85-89 % of drone recordings. Our strap-down features assume body frame everywhere. **Verified on our data: 299 of 337 drone recordings fit the world-frame law better** (2026-11-24 check, low-passed accel vs GT gravity). | Marco (284/337, separate physics fit), thisray (285/337; val probe 0.2253 -> 0.2018 from an unrotated world integral alone), AxisTilted2 (convention-aware gating), Hack2Publish (features for both gyro-z signs) | **Low**: emit strap-down features under both laws and let the network pick |
| 2 | **Physically exact time-scaling augmentation**: replay a chunk at speed s (gyro x s, non-gravity accel x s², labels x s; gravity split with the GT quaternion), drone-heavy, sometimes plus a spatial stretch | MobilityAI (3rd), Haozhe Zhou (off. 3rd), Hack2Publish, Bharath (full test -0.025, removes speed saturation), Lexxxxx (val -0.015), ilytix (val -0.013, public -0.022), ENIO. Against: AxisTilted2 (+1.6 % OOF) | Medium-low: our sampler already re-cuts with exact labels; add resampling, GT gravity, recompute dense + strap-down on the warped signal |
| 3 | **Per-frame gravity-direction input channels** (slow complementary filter, Gaussian trust on abs(\|a\|-g)); keep as extra channels, don't rotate the input | ilytix (public -0.065, val -0.0055), Lexxxxx (val -0.0055, 8 seeds), Marco (gravity-aligned dual-frame input), MobilityAI (learned attitude net). Our chunk-mean gravity drifts (8° over 20 s on human) | Low: one filter pass per recording, cached; 6 -> 9-14 channels |
| 4 | **Physics estimator after the network, fitted per recording** (network's dense velocity + uncertainty fused with IMU kinematics, gravity, zero-velocity periods; fits biases/scale/rotation) | **Marco (1st): -24 % on val (0.1647 -> 0.1251), every platform -17 to -27 %, needs >=16 s horizons**; thisray: -0.084 on full test; AxisTilted2: differentiable smoother; MobilityAI: RTS -0.002; ENIO: turn-kinematics speed gate -0.0046 | High but CPU-only, no GPU training (~400 lines numpy/scipy + an uncertainty head). Must run on every trajectory, no platform routing |
| 5 | **Embodiment conditioning**: a chunk/trajectory-level vector (pooled features or platform posterior) FiLM-modulates the features and/or scales outputs per axis | SPARO (2nd, core of their head), Haozhe Zhou (adaptive LayerNorm everywhere), ilytix (FiLM vs concat -0.0104 val, 3 seeds), MobilityAI, CoCEL (trajectory descriptor) | Low (~40 lines, zero-init FiLM) |
| 6 | **Several tokens per second into the sequence model** instead of one pooled vector | SPARO (-0.0088 val), Lexxxxx (5 tokens, -0.012 val), Haozhe (8/s), Hack2Publish (20/s), AxisTilted2 (4 Hz GRU) | Medium (GRU sequence gets K x longer) |
| 7 | **Bigger encoder + long schedule + EMA/SWA weights** | Marco 41M Conformer ~1M updates; Hack2Publish wide trunk 0.166 -> 0.154 private; MobilityAI 4.4M full-rate encoder + EMA. Our wider GRU gave nothing, so capacity belongs in the encoder (inferred) | Medium; GPU (Modal). EMA trivial |

### Tier 2: cheap, single-team evidence

- **Shorter training chunks**: L 32 vs 64 val 0.238 -> 0.220 (Bharath); K 40 best (Lexxxxx). Trivial (`--L 32`).
- **Stronger regularization**: dropout 0.3, weight decay 0.1 (ours 0.1 / 1e-4): -0.008 val (Bharath). Trivial.
- **Label cleaning**: mask bad GT windows from the loss and the metric (car pose jumps, `car_val_0007` w30-53,
  `car_val_0008`, `dog_val_0001` w682-683, all of `dog_val_0010`); ~5 % of car val error (CoCEL). Easy, also
  de-noises our val.
- **Offset TTA**: average reads shifted by ±19/39/58 samples, -1.7 to -2.7 % on every held-out run (CoCEL);
  thisray: 16 shifted views + per-axis median. Easy.
- **Use the dense head at inference** (window = blend of dense-token mean and window head; Marco). Trivial.
- **Linear drag-law head** v += M(h)(ā/g - c(h)): -0.011 val, drone AVE 0.465 -> 0.431 (Bharath). Very low.
- **Mirror augmentation for car and dog only** (acc/gyro/labels x (-,-,+)): car -2.4 %, dog -4.4 %, drone
  worse (CoCEL). Easy.
- **ATE20 inside the loss** on official 20-m segments as a fine-tune: -1.45 % (AxisTilted2); but ilytix found
  it hurts and our drift loss hurt twice. Low priority.
- **Masked-IMU self-supervised pre-training** of the encoder: -0.014 val (Lexxxxx). Medium-high.

### Consistently negative (skip)

Rotation augmentation (CoCEL monotonically worse 0-30°, ilytix badly worse, Bharath worse; thisray -0.0014),
output smoothing (Bharath), a global output gain or zero clamp (ilytix), causal-only context (ilytix +0.04),
rotating the input into the gravity frame instead of adding channels (ilytix +0.043 public).

### Not usable under our rules

Tuning on the 89 test trajectories via the organizers' scoring service (thisray, MobilityAI constants), pairing
two test recordings (MobilityAI two-IMU averaging), prediction ensembles of separately trained networks (SPARO's
4-model mean; distillation into one network is a grey zone), routing trajectories to operators by recovered
platform/frame (thisray; the clean variant runs every operator on every trajectory and lets one learned readout
mix them).

### Validation

Val cannot see the main test difficulty (fast, high-rotation drones; one family has 0 val trajectories). Add,
as Bharath did: (a) val drones time-warped x1.3/1.6/2.0 with the predicted/true speed ratio, and (b) a holdout
of the fastest training flights (the racing family `drone_train_0000-0042`). Use these next to val for Tier 1
items 1-3.

### Suggested order

1. Quick batch (Modal): world-frame-aware strap-down features (1), gravity channels (3), label cleaning,
   L 32 + dropout 0.3 / wd 0.1, dense head at inference, offset TTA; plus the fast-drone diagnostics.
2. Time-warp augmentation (2), judged on the fast-drone check.
3. FiLM embodiment conditioning (5) and multi-token per second (6).
4. The per-recording physics estimator (4), Marco-style, once the network is stronger.

## Re-fetching the material

```bash
cd external/winners   # each into its own directory; GIT_LFS_SKIP_SMUDGE=1 skips the weights
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/Marco-intelligence/tartanimu-marco 01-marco
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/jivvon2/tartanimu-sparo 02-sparo
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/hoppery/tartanimu-iros2026-mobilityai 03-mobilityai
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/haozheee/imu_odometry_challenge_iros26 04-haozhe-zhou
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/AxisTilted2/tartanimu-iros2026 05-axistilted2
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/gn01697933/tartanimu-iros2026-unified-model 06-thisray
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/mdhamidhosen/tartanimu-unified-hosen42 07-hack2publish-hf
git clone --depth 1 https://github.com/hamidhosen42/TartanIMU-Challenge-Multi-Platform-Inertial-Odometry 07-hack2publish-github
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/BShankar1080/tartanimu-iros2026 08-bharath-shankar
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/pash03023/TartanIMU-CoCEL_POSTECH 11-cocel-postech
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/arattan7272/tartanimu-lnresnet off08-enio
git clone --depth 1 https://github.com/Jadiouo/tartanimu-unified-io off09-lexxxxx-github
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://huggingface.co/LexHo/tartanimu-a3v20 off09-lexxxxx-hf
git clone --depth 1 https://github.com/mohosin9602/inertialOdometrytartanimuC off10-ilytix
# Marco's talk slides (public Drive folder 1qbXadwk29wcOSYOYnum6SvOMxdFVS9Dr):
curl -sL "https://drive.google.com/uc?export=download&id=1n0bU6n0JyFuKC2ckZhNmBz0dsdu61O0u" -o 01-marco-drive/Marco_IMU_Challenge_talk.pdf
```
