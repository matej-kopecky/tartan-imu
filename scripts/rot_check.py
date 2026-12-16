"""Mount-rotation check (train_context.rot_check) on saved runs, on the CPU.

uv run python scripts/rot_check.py c128_lr4 c128_lr4_s1
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_context as tc

from timu.data import REPO, load_windows

torch.set_num_threads(10)
Xva, iva = load_windows("val")
for name in sys.argv[1:]:
    run = REPO / "experiments" / name
    cfg = json.loads((run / "config.json").read_text())
    a = tc.parse(["--name", cfg["name"]])
    for k, v in cfg.items():  # older runs lack newer flags: those keep their defaults
        setattr(a, k, v)
    feat = tc.Feat(a)
    model = tc.build_model(a, feat)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    norm = np.load(run / "norm.npz")
    mean, std = norm["mean"].reshape(1, 6), norm["std"].reshape(1, 6)
    rc = tc.rot_check(model, feat, a.infer_L or a.L, mean, std, Xva, iva)
    print(f"{name}\n{rc.round(4).to_string()}\n", flush=True)
