# TartanIMU Challenge workspace

Post-deadline attempt at the Kaggle
[TartanIMU Challenge: Multi-Platform Inertial Odometry](https://www.kaggle.com/competitions/tartan-imu-challenge-iros2026)
(IROS 2026): one model predicts 3-D body-frame velocity from 1 s of raw IMU across car, legged dog,
drone and human.

```bash
uv sync                               # CPU torch env
scripts/download_data.sh              # data -> data/raw (accept the rules on kaggle.com first)
scripts/clone_external.sh             # baseline code, scoring Space, model card -> external/
uv run python scripts/calibrate_solution.py   # val reference scores
scripts/submit.sh pred.csv "message"  # late submission + log
```

See `CLAUDE.md` for the rules we follow, the repo layout and the workflow, `docs/` for the
competition pages and forum threads.
