"""What does the predictor imagine after each of its six layers?  Turns the half-finished numbers after a layer into a guess and draws the block.
plain  = the later layers are skipped, so the half-finished numbers go straight to the last step. Honest but can be blurry early on.
fitted = a straight-line translation from the numbers after that layer to those after the last one, learned on the first scene set only.
         It copies the model's own final numbers, never the truth, and is measured and drawn on new scenes.
Uses the pushes saved for heads.py.   python lens.py HOME OUT_PREFIX"""
import json, sys
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
import topup as U, where
H, OUT = Path(sys.argv[1]), sys.argv[2]; ORI = H.parent / "original"; m = U.model(H / "hf_pusht"); rd = where.reader(); LAY = m.predictor.transformer.layers; N = len(LAY); assert N == 6
def load(keep):
    """Clean pushes grouped by number of pictures: index, codes, moves, start, end; and per push scene, kind, px moved, the original's error."""
    G, info = {}, []
    for f in sorted((ORI / "out").glob("pressed_0.5_*.json")):
        if not keep(int(f.stem.split("_")[-1])): continue
        w = torch.load(ORI / f"out/windows_{f.stem[8:]}.pt", weights_only=False); rows = json.load(open(f)); assert len(rows) == len(w["win"])
        for r, x in zip(rows, w["win"]):
            if r[1] != 5: G.setdefault(len(x[0]), []).append((len(info), *x)); info.append((r[0], r[1], r[2], r[7]))
    t = lambda v: torch.tensor(np.array(v), dtype=torch.float32).cuda()
    return [([i[0] for i in g], torch.stack([i[1] for i in g]).cuda(), torch.stack([i[2] for i in g]).cuda(), t([i[3][:5] for i in g]), t([i[4][:5] for i in g])) for g in G.values()], np.array(info), w["L"].cuda()
mode, SEEN, FIT = {"skip": None, "fit": None, "keep": False}, {}, {}
def hook(l):
    def go(_, a, o):
        if mode["keep"]: SEEN[l] = o[:, -1].clone(); SEEN[-1] = a[0][:, -1].clone() if l == 0 else SEEN[-1]
        if mode["skip"] is not None and l > mode["skip"]: return a[0]
        if mode["fit"] is not None:
            if l == 0 and mode["fit"] == -1: SEEN["x"] = a[0][:, -1]
            if l == mode["fit"]: SEEN["x"] = o[:, -1]
            if l == N - 1: M, b = FIT[mode["fit"]]; o = o.clone(); o[:, -1] = SEEN["x"] @ M + b; return o
    return go
for l, x in enumerate(LAY): x.register_forward_hook(hook(l))
@torch.inference_mode()
def run(data, **k):
    mode.update({"skip": None, "fit": None, "keep": False, **k}); P, info, L = data; Y = torch.zeros(len(info), 6).cuda(); S = {}
    for idx, z, a, _, _ in P:
        Y[idx] = rd(m.predict(z, m.action_encoder(a))[:, -1])
        if k.get("keep"): [S.setdefault(l, torch.zeros(len(info), v.shape[-1]).cuda()).__setitem__(idx, v) for l, v in SEEN.items() if l != "x"]
    mode.update({"skip": None, "fit": None, "keep": False}); return (Y, S) if k.get("keep") else Y
A, B = load(lambda s: s < 102000), load(lambda s: s >= 102000); L = B[2]
_, S = run(A, keep=True); scene = A[1][:, 0]
for l in range(-1, N):   # ridge, strength picked on held-back scenes of the first set
    X, y = S[l].double(), S[N - 1].double(); tr = torch.tensor(scene % 5 != 0).cuda(); mx, my = X[tr].mean(0), y[tr].mean(0); C, D = (X[tr] - mx).T @ (X[tr] - mx), (X[tr] - mx).T @ (y[tr] - my); I = torch.eye(len(C), dtype=torch.double).cuda() * C.diagonal().mean()
    M = min((torch.linalg.solve(C + r * I, D) for r in (1e-4, 1e-3, 1e-2, 1e-1, 1)), key=lambda M: ((X[~tr] - mx) @ M + my - y[~tr]).pow(2).mean().item()); FIT[l] = (M.float(), (my - mx @ M).float())
n = len(B[1]); P0, P1 = torch.zeros(n, 5).cuda(), torch.zeros(n, 5).cuda()
for idx, _, _, p, q in B[0]: P0[idx], P1[idx] = p, q
T = where.target(P1); C1 = where.corners(T, L); kind, moved = B[1][:, 1], B[1][:, 2]; k = (moved >= 15) & (moved < 40); wall, far = k & np.isin(kind, (2, 3, 4)), k & (kind == 0)
deg = lambda y: ((torch.rad2deg(torch.atan2(y[:, 5], y[:, 4]) - P0[:, 4]) + 180) % 360 - 180).cpu().numpy(); go = lambda y: (y[:, 2:4] * 128 + 256 - P0[:, 2:4]).cpu().numpy(); td, tg = deg(T), go(T)
full = run(B); err = lambda y: (where.corners(y, L) - C1).norm(dim=-1).mean(-1).cpu().numpy()
print(f"check: the original's error differs from pressed.py by at most {np.abs(err(full) - B[1][:, 3]).max():.3f} px (only 0 for the original)")
def line(name, y):
    o = []
    for on in (wall, far): t = on & (np.abs(td) > 5); o.append(f"{err(y)[on].mean():5.1f} px  moved {(go(y)[on] * tg[on]).sum() / (tg[on] ** 2).sum():4.0%}  turned {(deg(y)[t] * td[t]).sum() / (td[t] ** 2).sum():4.0%}")
    print(f"  {name:22s} wall {o[0]}   far {o[1]}")
print(f"new scenes, {wall.sum()} wall and {far.sum()} far pushes: error, and share of the real movement and turning (over 5 degrees) imagined"); PL, FI = [], []
for l in range(-1, N): PL.append(run(B, skip=l)); FI.append(run(B, fit=l)); line(f"plain, after {l + 1} layers", PL[-1]); line("fitted", FI[-1])
line("whole model", full); print(f"after all six, plain equals the whole model: {torch.allclose(PL[-1], full, atol=1e-4)}")
c = np.flatnonzero(wall & (np.abs(td) > 15)); c = c[np.argsort(B[1][c, 3], kind="stable")]; pick = [c[int(q * (len(c) - 1))] for q in (.25, .5, .75)]; print(f"drawn: 3 of {len(c)} wall pushes that turn over 15 degrees, at the 25, 50 and 75% places of the original's error: {pick}")
for name, Ys in (("plain", PL), ("fitted", FI)):
    fig, ax = plt.subplots(3, N, figsize=(2.1 * N, 7.6), facecolor="white")
    for r, i in enumerate(pick):
        s0, mid = where.corners(where.target(P0[i:i+1]), L)[0].cpu().numpy(), None; e1 = C1[i].cpu().numpy(); mid = (s0.mean(0) + e1.mean(0)) / 2
        for j in range(N):
            g = where.corners(Ys[j + 1][i:i+1], L)[0].cpu().numpy(); q = ax[r, j]
            for v, st in ((s0, dict(fc="#dddddd", ec="none")), (e1, dict(fc="none", ec="#2a9d5c", lw=2)), (g, dict(fc="none", ec="#e07020", lw=2, ls="--"))):
                for h in range(0, len(v), 4): q.add_patch(plt.Polygon(v[h:h+4], **st))
            for w in (5, 506): q.axvline(w, color="black", lw=3); q.axhline(w, color="black", lw=3)
            q.plot(*P0[i, :2].cpu().numpy(), "o", color="#3a78c9", ms=8); q.set_xlim(mid[0] - 95, mid[0] + 95); q.set_ylim(mid[1] + 95, mid[1] - 95); q.set_aspect("equal"); q.set_xticks([]); q.set_yticks([])
            if r == 0: q.set_title(f"after layer {j + 1}", fontsize=11)
            q.set_xlabel(f"turn {deg(Ys[j + 1])[i]:+.0f}° (real {td[i]:+.0f}°)", fontsize=9)
    fig.legend(handles=[plt.Line2D([], [], color="#dddddd", lw=8, label="start"), plt.Line2D([], [], color="#2a9d5c", lw=2, label="really ends here"), plt.Line2D([], [], color="#e07020", lw=2, ls="--", label="what the model imagines"), plt.Line2D([], [], color="#3a78c9", marker="o", ls="", ms=8, label="the dot that pushes"), plt.Line2D([], [], color="black", lw=3, label="wall")], loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, 1), h_pad=1.6); fig.savefig(f"{OUT}_{name}.png", dpi=110); plt.close(fig)
