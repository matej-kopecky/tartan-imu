"""Re-run train_context.final_eval (val score, dense blend, offset TTA, fast-drone check, test CSV) on a saved run.

uv run python scripts/eval_context.py experiments/<run>      # writes experiments/<run>/eval/
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_context as tc

from timu.data import load_windows
from timu.metric import load_solution


def main():
    run = Path(sys.argv[1]).resolve()
    cfg = json.loads((run / "config.json").read_text())
    a = tc.parse(["--name", cfg["name"]])
    for k, v in cfg.items():  # older runs lack newer flags: those keep their defaults
        setattr(a, k, v)
    torch.set_num_threads(12)
    feat = tc.Feat(a)
    model = tc.build_model(a, feat)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    norm = np.load(run / "norm.npz")
    mean, std = norm["mean"].reshape(1, 6), norm["std"].reshape(1, 6)
    Xva, iva = load_windows("val")
    out = run / "eval"
    out.mkdir(exist_ok=True)
    tc.final_eval(
        model,
        a,
        feat,
        mean,
        std,
        out,
        iva,
        tc.prep_split(iva, Xva, feat),
        load_solution("val"),
        f"{a.name}: re-evaluated by scripts/eval_context.py",
    )


if __name__ == "__main__":
    main()
