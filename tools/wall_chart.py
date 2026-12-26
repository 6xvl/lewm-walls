"""Draws images/wall_error.png from pressed.py's saved rows: original model against the three wall + human versions."""
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = Path("data"); K = ["Far from\nwalls", "Near,\nno touch", "Hits\na wall", "Pressed\non a wall", "In a\ncorner"]
def err(h):
    X = np.array(sum((json.load(open(f)) for f in sorted((h / "out").glob("pressed_0.5_*.json"))), [])); k = (X[:, 2] >= 15) & (X[:, 2] < 40)
    return np.array([X[k & (X[:, 1] == i), 7].mean() for i in range(5)])
a, b = err(D), np.mean([err(D / f"topup/wallmix_{s}") for s in range(3)], 0); x = np.arange(5); print(a.round(1), b.round(1))
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
for y, off, c, l in ((a, -.2, "#C2553A", "Original"), (b, .2, "#2F6F8F", "After wall + human examples")):
    for r, v in zip(ax.bar(x + off, y, .38, color=c, label=l), y): ax.text(r.get_x() + .19, v + .6, f"{v:.0f}", ha="center", fontsize=10)
ax.set_xticks(x, K); ax.set_ylabel("Average miss, in pixels"); ax.set_title("How far off the guess is, 5 steps ahead", loc="left"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(Path(__file__).parent.parent / "images/wall_error.png")
