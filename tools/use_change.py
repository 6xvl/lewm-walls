"""Uses the weight change of the top-up training itself, with no new training: averages the runs and makes the wall-only part stronger.
W = average change of wallmix_0..2, O = average change of openmix_0..2, W-O = what only the wall examples added.
  python use_change.py make     writes data/topup/change/NAME and prints the folders, for pressed.py run
  python use_change.py show     wall and far error in px (as in swap.py) and error on human demonstrations never trained on"""
import json, shutil, sys
import numpy as np, torch
from pathlib import Path
HOME = Path("data"); OUT = HOME / "topup"; NEW = OUT / "change"
MIX = {"W": (1, 0), "O": (0, 1), "1.5W": (1.5, 0), "O+2(W-O)": (2, -1), "O+3(W-O)": (3, -2), "W-O": (1, -1)}   # times W, times O
if sys.argv[1] == "make":
    load = lambda h: torch.load(h / "hf_pusht/weights.pt", map_location="cpu", weights_only=True)
    o = load(HOME); mean = lambda arm: {k: sum(c[k].double() - o[k].double() for c in C) / 3 for C in [[load(OUT / f"{arm}_{s}") for s in range(3)]] for k in o if o[k].is_floating_point()}
    W, O = mean("wallmix"), mean("openmix")
    for name, (w, v) in MIX.items():
        h = NEW / name; (h / "hf_pusht").mkdir(parents=True, exist_ok=True); (h / "out").mkdir(exist_ok=True); shutil.copy(HOME / "hf_pusht/config.json", h / "hf_pusht")
        torch.save({k: (o[k].double() + w * W[k] + v * O[k]).to(o[k].dtype) if k in W else o[k] for k in o}, h / "hf_pusht/weights.pt"); print(h.as_posix())
else:
    import topup as U
    rows = lambda h: np.array(sum((json.load(open(f)) for f in sorted((h / "out").glob("pressed_0.5_*.json"))), []))
    X0 = rows(HOME); k = (X0[:, 2] >= 15) & (X0[:, 2] < 40); wall, far = k & np.isin(X0[:, 1], (2, 3, 4)), k & (X0[:, 1] == 0); demo = U.check(True)
    print(f"{'model':14s}{'wall':>7s}{'far':>7s}{'human':>8s}   px, px, error/change")
    for name, h in [("original", HOME)] + [(f"{a}_{s}", OUT / f"{a}_{s}") for a in ("wallmix", "openmix") for s in range(3)] + [(n, NEW / n) for n in MIX]:
        X = rows(h); assert len(X) == len(X0) and np.array_equal(X[:, :3], X0[:, :3]), f"{name}: different pushes"
        print(f"{name:14s}{X[wall, 7].mean():7.1f}{X[far, 7].mean():7.1f}{U.error(U.model(h / 'hf_pusht'), *demo):8.3f}")
