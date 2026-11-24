# 4. Haozhe Zhou — private 0.15694

Kaggle: private 0.15694 (rank 4), public 0.28283 (rank 9 on public), 7 submissions, single member
`haozhezhou0000` (`data/lb/private.csv`, `data/lb/*publicleaderboard*.csv`). Organizers' official top 10 of
2026-09-27: 3rd (`docs/winners/README.md`). File paths below are relative to `external/winners/04-haozhe-zhou/`.

**Identity check.** The repo is the Hugging Face model repo `haozheee/imu_odometry_challenge_iros26`. It is not
on GitHub; the git remote is https://huggingface.co/haozheee/imu_odometry_challenge_iros26. It belongs to this
team:
- the README's contact is "Haozhe Zhou, Carnegie Mellon University" (an email is given);
- the README's "Kaggle public leaderboard 0.28283" equals the public score of team "Haozhe Zhou" on our
  leaderboard snapshot;
- `submission.csv` (30,644 rows) has md5 `b6d8a000…`, the md5 the README states.

**One-line summary.** One 12.9 M-parameter encoder–decoder transformer over 64-s chunks.
- A strided conv stem plus a gated multi-resolution log-STFT branch makes 8 tokens per second.
- A chunk-level "embodiment state vector" (masked mean/std/max of all tokens) modulates every LayerNorm
  (adaptive LN).
- 6 conformer-style encoder blocks with RoPE, then 3 decoder blocks whose queries are 4 sub-window slots per
  second. The window velocity is the mean of the 4.
- Training: physically consistent re-timing and spatial stretching; platform labels as auxiliary supervision;
  train+val with a longer schedule.
- No physics post-processing, no TTA beyond overlapping chunks, no EMA mentioned.

- **Sources read (all text files, in full):** `README.md`, `config.json`, `model.py` (149 lines), `infer.py`
  (53 lines), `requirements.txt`, `requirements-lock.txt` (torch 2.9.0+cu128, numpy 1.23.5, pandas 2.3.0,
  Python 3.10.13, Quadro RTX 8000), `.gitattributes`, `submission.csv`. `model.pt` is an LFS pointer
  (51,592,983 bytes). That matches the 12,883,267 parameters I count from the layer shapes × 4 bytes
  (51,533,068) plus pickle overhead.
- **Not in the repo:** training code, data pipeline, augmentation code, loss code and the technical report.
  The README says "Details are in the technical report", but it is not included or linked. Everything about
  training below comes from the README's prose only. Optimizer, lr, schedule, epochs/steps, batch, loss
  types and weights, seeds and compute are **not stated**.

## Input & preprocessing

- **Input:** raw 200 Hz 6-axis IMU of the whole chunk as one stream, imu [B, 200·T, 6] (`model.py:3-9`).
- **Scaling:** accel divided by 9.81 (units of g), gyro in rad/s unchanged. No mean/std normalisation; gravity
  stays in the signal (`infer.py:42`).
- **Padding:** if a recording has fewer than 200·nw frames, its last sample is repeated (`infer.py:43-44`).
- **Conv stem:**
  - Conv1d(6→64, k7) + GELU → Conv1d(64→128, k5, stride 5) + GroupNorm(8) + GELU → Conv1d(128→256, k5, stride 5)
    + GroupNorm(8) + GELU.
  - Total stride 25, so 8 tokens per second (one per 0.125 s), 512 tokens per 64-s chunk (`model.py:19,
    88-91, 118`).
- **Spectral branch** (config `spec2: false`, `specn: 4`, so the `log_bands` variant):
  - |STFT| per channel with Hann windows of 50/100/200/400 samples (0.25/0.5/1/2 s), hop 25 (one token),
    `center=True`, DC bin dropped.
  - Each STFT is pooled into 24 log-spaced bands from its lowest resolvable frequency to 100 Hz, then
    log1p(10·x).
  - 6 × 24 × 4 = 576 features per token → MLP(576→256→256). Added to the tokens through a sigmoid gate computed
    from the conv tokens (`model.py:94-102, 110-114, 127-129`).
- **No hand-made physics features:** no gyro integration, gravity estimate or strap-down channels.

## Architecture (`IMUOdometry`, 12.88 M parameters, my count from the shapes)

Config: d 256, 8 heads, `enc 6`, `dec 3`, `conformer 7`, `ada true`, `T 64` (`config.json`;
`infer.py:8-11`).

1. **Tokens:** the conv stem plus the gated log-STFT features, [B, S = 8T, 256] (`model.py:118-129`).
2. **Embodiment state vector c:** masked mean, std and max of all tokens in the chunk (3·256) → LayerNorm →
   MLP(768→256→256), computed once per chunk before the encoder (`model.py:136-138`).
3. **Adaptive LayerNorm ("ada"):** in every block, each LayerNorm output y becomes y·(1 + γ(c)) + β(c), with
   one (γ, β) pair per stream from one Linear on c (`model.py:47-55, 67-68`). This is the only platform
   mechanism: continuous and soft, with no router, gate or expert.
   - README: "There is no platform label, classifier, routing or per-platform expert at inference. The
     LayerNorms are adapted automatically … at training time, the platform label is used as an auxiliary
     supervision signal."
   - The training-only auxiliary heads were removed from the released weights (README Q5). Which tensor the
     platform loss acts on is not stated; most likely c (inferred).
4. **Encoder:** 6 pre-norm blocks.
   - Full bidirectional self-attention over all 512 tokens of the chunk, padding-masked.
   - RoPE with base 1000 on positions in token units (`model.py:22-29, 132, 140-141`).
   - Then a conformer conv module, kernel 7 (`conformer: 7`): LN → pointwise Conv(256→512) → GLU → depthwise
     Conv k7 → LayerNorm → SiLU → pointwise. Padding is zeroed (`model.py:59-62, 73-77`).
   - Then FFN 4·d with GELU.
5. **Global latent z:** MLP(mean ⊕ max of the encoder output) (`model.py:105, 142`).
6. **Decoder:**
   - T·Q = 256 queries for a 64-s chunk (Q = 4 per window, one per 0.25 s sub-window).
   - Each query is a learned slot embedding (4 × d, the same for every window) plus z. Queries carry no
     per-window absolute embedding; their position enters only through RoPE.
   - Query positions (i + 0.5)·2 token units, i.e. sub-window centres (`model.py:106, 144-146`).
   - 3 blocks, each with: cross-attention to the encoder memory (RoPE on both sides) → self-attention over all
     queries → FFN, all with adaptive LN from c (`model.py:66-72, 107, 147-148`).
7. **Head:** LN → Linear → GELU → Linear(3) per query, giving the body-frame velocity of each 0.25-s
   sub-window. The window velocity is the mean of its 4 sub-windows (`model.py:7-9, 108, 149`; `infer.py:24`).

**Temporal context:** one 64-s chunk, bidirectional, with full attention (every token sees all 64 s).
**Parameters by part:** encoder 7.52 M, decoder 4.34 M, stem 0.21 M, spectral 0.28 M, conditioning 0.26 M.

## Targets & losses

- **Not stated.**
- The output definition implies 0.25-s sub-window velocity targets during training (inferred from
  `model.py:7-9`: "velocity of the sensor in the sensor frame (m/s) for each 0.25 s sub-window; the velocity
  of a window is the mean over its Q sub-windows"). Only the window mean is used at inference.
- `config.json` has `"aux_g": 1.0`. Neither `model.py` nor `infer.py` reads it. Likely the weight of a
  training-only auxiliary head; the name suggests gravity (inferred).
- A platform-label auxiliary loss was used in training (README). Its type and weight are not stated.
- Nothing aimed at ATE20 is described.

## Training

- **Augmentation** (README): "we re-time and spatially stretch the training trajectories while keeping the IMU
  signals physically consistent". Ranges and probabilities are not stated. This is the same family as 3rd
  place's time-scaling (v·s, ω·s, a_lin·s²) and amplitude scaling (v·k, a_lin·k) (inferred).
- **Platform label** used only as auxiliary supervision (README Q2).
- **Model selection:** "architecture search on the original split of `train` and `val`"; design choices made
  on `val`; "very few submissions" (7 in total).
- **Final model:** trained on train + val combined "with a longer schedule" (README Q4–Q5).
- **Chunk length:** `T: 64` in the config, matching the 64-s inference chunk. The training chunk length is
  likely 64 windows (inferred). The `valid` mask in `forward` (`model.py:116-148`) supports padded
  variable-length chunks.
- **Not stated:** optimizer, lr, schedule, steps/epochs, batch size, sampling scheme, rotation, noise or bias
  augmentation, sub-window phase shifts, seeds, compute and time. The submission CSV was produced on a Quadro
  RTX 8000 (`requirements-lock.txt`); the training hardware is not stated.

## Inference (`infer.py`)

- **Per trajectory:** windows sorted by `win_idx`, IMU loaded from `test/<traj_id>.npz` (`infer.py:40-46`).
- **Overlapping chunks:** chunk length L = min(64, nw), stride 32.
  - Starts at 0, 32, … < nw − 64, plus a last chunk aligned to the end (`infer.py:5, 17-18`).
  - Trajectories shorter than 64 windows run as one chunk of exactly nw windows, with no padding (attention
    handles variable length).
- **Blending:** squared-triangular weights w_i = min(i + 1, L − i)², normalised per window (`infer.py:19-27`).
  Each window is covered by 2 chunk placements in the interior.
- **Precision:** fp16 autocast on CUDA, batches of up to 64 chunks (`infer.py:21-24`).
- **What the README says is not used:** TTA, ensembles and checkpoint averaging (Q3). No output scaling, speed
  gates or physics post-processing in the code.
- The README's "no TTA" answer differs from host post 742864 §3, which counts overlapping chunks as TTA. The
  same terminology mismatch appears for 7th place (inferred).

## Data quirks handled

- **Nothing visible in the released code.** No gyro-sign handling, no time-offset handling, no handling of the
  two-IMU racing flights, no filtering, no excluded recordings. Whether training did any of this is not
  stated.
- The only data handling in the code is padding a short final window by repeating the last sample
  (`infer.py:43-44`) and running variable-length chunks for short trajectories.

## Reported results

- **Kaggle:** public 0.28283, private 0.15694.
- **Organizers' scoring service, all 89 test sequences** (README, same submission md5). The last column is my
  computation of each platform's share of the score:

| Platform | ATE20 (m) | AVE (m/s) | RTE@5s (m) | Share of score |
|---|---|---|---|---|
| Car | 0.38504 | 0.06799 | 0.30095 | 12.3 % |
| Human | 0.53125 | 0.05126 | 0.29518 | 12.9 % |
| Dog | 0.39942 | 0.07339 | 0.36021 | 13.0 % |
| Drone | 0.93501 | 0.50103 | 2.31594 | 61.9 % |
| **Mean** | **0.56268** | **0.17342** | 0.81807 | score **0.21367** |

  The score recomputes exactly: 0.6·0.17342/0.7356 + 0.4·0.56268/3.116 = 0.2137.
- **Val scores and ablations:** not stated. They would be in the technical report, which is not available.
- **For scale, ours on val** (not the same data as the test numbers above): drone AVE 0.388 / ATE20 0.96,
  car 0.114 / 0.50, dog 0.092 / 0.46, human 0.085 / 0.56 (`experiments/README.md`, modal_all_e200). Their
  non-drone test AVEs (0.05–0.07 m/s) are well below our non-drone val AVEs (0.085–0.114).

## Compared with our model — ideas we do not have yet

Ranked by likely impact. There are no ablation numbers in this repo, so the evidence is mostly "the 4th-place
(official 3rd) model does this" plus agreement with other teams. Ours: per-second CNN (158 K) + 2-layer BiGRU
(hidden 128) over 64-s chunks, about 0.75 M parameters in total (inferred); val 0.218, private 0.237.

1. **Physically consistent re-timing and spatial stretching.**
   - *Evidence:* the README names it as the augmentation. 3rd place (MobilityAI) uses the same family with
     concrete ranges: s ∈ [1/1.3, 1.3]; drone amplitude k ∈ [1.4, 2.4]. Two of the top four teams.
   - *Effort:* medium. Separate gravity with the GT quaternion, resample the frame index, scale linear accel,
     gyro and velocity, recompute the window-mean labels. We have no augmentation of this kind (only phase
     shifts).
2. **Sub-second tokens with attention over the whole chunk.**
   - *What:* 8 tokens per second through 6 transformer + conformer-conv blocks, so the sequence model sees
     timing inside each second. Ours pools each second to one 192-d vector before the GRU.
   - *Evidence:* no ablation. Their non-drone test AVE is 0.05–0.07 m/s against our non-drone val AVE of
     0.085–0.114 (different data, so only indicative).
   - *Effort:* high. A new model about 17× ours in parameters (12.9 M); GPU-only training on Kaggle. A cheaper
     step: keep our CNN but stop pooling to 1 vector per second (e.g. 4–8 tokens per second) and feed those to
     the GRU.
3. **Chunk-level embodiment conditioning (adaptive LayerNorm / FiLM everywhere).**
   - *What:* the mean, std and max of all tokens of the 64-s chunk → a vector c that scales and shifts every
     normalised stream. Platform labels supervise it in training.
   - *Fit with what we have:* our 0.1 platform CE head does not feed back into the trunk.
   - *Evidence:* no ablation. 3rd place also uses FiLM from window statistics plus chunk-level soft routing.
   - *Effort:* low. Pool CNN features over the chunk, then an MLP gives (γ, β) for the GRU input and the head.
4. **Multi-resolution log-STFT branch.**
   - *What:* windows of 0.25/0.5/1/2 s, 24 log bands each, gated into the tokens.
   - *Fit with what we have:* we have no explicit spectral input. 3rd place adds an rFFT branch too.
   - *Effort:* low (torch.stft plus a small MLP).
5. **Window output defined as the mean of the sub-window outputs.**
   - *What:* 4 queries per second, and the scored window is their mean. Our dense head (10 sub-steps,
     weight 0.5) is only auxiliary; the window head is separate.
   - *Evidence:* none here.
   - *Effort:* trivial. Output the window as the mean of our dense head (or blend the two) and compare on val.
6. **Train+val with a longer schedule.** We already do this (private 0.237). Their schedule length is not
   stated.
7. **Nothing new at inference.** Overlapping 64-s chunks with squared-triangular weights at stride 32 is less
   overlap than our Hann-weighted stride 16. Their score shows that a pure network, with no physics
   post-processing, no pair tricks, no output scaling and no TTA, reaches private 0.157.
