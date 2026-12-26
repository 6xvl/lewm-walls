"""Which part of a trained copy carries what it learned?  Puts one part of a copy into the original, and the original's part into the copy.
  python swap.py make PART ARM...     PART = pred_proj, predictor or action_encoder; ARM = wallmix_0 and so on. Prints the new folders
  python swap.py show PART ARM...     after pressed.py run on them: error at the wall and far away, in px, same pushes for every model
ARM+PART = the original with only that part of the copy.  ARM-PART = the copy with the original's part back."""
import json, shutil, sys
import numpy as np, torch
from pathlib import Path
HOME = Path("data"); OUT = HOME / "topup"
cmd, part, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
load = lambda h: torch.load(h / "hf_pusht/weights.pt", map_location="cpu", weights_only=True)
if cmd == "make":
    o = load(HOME); mine = lambda k: k.startswith(part + "."); assert any(map(mine, o)), f"no part {part}"
    for arm in arms:
        c = load(OUT / arm); assert c.keys() == o.keys()
        for sign, inner, rest in (("+", c, o), ("-", o, c)):
            h = OUT / f"swap/{arm}{sign}{part}"; (h / "hf_pusht").mkdir(parents=True, exist_ok=True); (h / "out").mkdir(exist_ok=True)
            shutil.copy(HOME / "hf_pusht/config.json", h / "hf_pusht"); torch.save({k: (inner if mine(k) else rest)[k] for k in o}, h / "hf_pusht/weights.pt"); print(h.as_posix())
else:
    def rows(h): return np.array(sum((json.load(open(f)) for f in sorted((h / "out").glob("pressed_0.5_*.json"))), []))
    X0 = rows(HOME); k = (X0[:, 2] >= 15) & (X0[:, 2] < 40); wall, far = k & np.isin(X0[:, 1], (2, 3, 4)), k & (X0[:, 1] == 0)
    print(f"{'model':30s}{'wall':>7s}{'far':>7s}   px, {wall.sum()} and {far.sum()} pushes\n{'original':30s}{X0[wall, 7].mean():7.1f}{X0[far, 7].mean():7.1f}")
    ids = np.unique(X0[:, 0]); rng = np.random.default_rng(0); draw = rng.integers(0, len(ids), (2000, len(ids)))
    def gain(X, on):  # better than the original, with its 95% range over scenes
        d = (X0[:, 7] - X[:, 7]) * on; by = np.array([[d[X0[:, 0] == i].sum(), on[X0[:, 0] == i].sum()] for i in ids]); b = by[draw].sum(1); a, c = np.percentile(b[:, 0] / b[:, 1], (2.5, 97.5)); return f"{d.sum() / on.sum():+5.1f} ({a:+.1f} to {c:+.1f})"
    for arm in arms:
        for name, h in ((arm, OUT / arm), (f"{arm}+{part}", OUT / f"swap/{arm}+{part}"), (f"{arm}-{part}", OUT / f"swap/{arm}-{part}")):
            X = rows(h); assert len(X) == len(X0) and np.array_equal(X[:, :3], X0[:, :3]), f"{name}: different pushes"
            print(f"{name:30s}{X[wall, 7].mean():7.1f}{X[far, 7].mean():7.1f}   better at the wall {gain(X, wall)}, far {gain(X, far)}")
