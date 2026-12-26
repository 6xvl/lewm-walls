"""What does each of the predictor's 96 attention heads (6 layers of 16) do for the guess, at walls and far away?
One head at a time gets its average output instead of its real one (so it says nothing about this push), then the guess error is
measured in px, on the same pushes as pressed.py. worse by = error with the head silenced minus error with it.
Needs pressed.py run on .../original (and HOME, if another) for both scene sets: seeds below 102000 to choose heads, from 102000 on only to confirm them.
  python heads.py HOME"""
import json, sys
import numpy as np, torch
import topup as U, where
from pathlib import Path
H = Path(sys.argv[1]); N, K, D = 6, 16, 64
m = U.model(H / "hf_pusht"); rd = where.reader(); outs = [l.attn.to_out[0] for l in m.predictor.transformer.layers]
assert len(outs) == N and all(o.in_features == K * D for o in outs)

def load(keep):
    """Pushes that moved the block 15 to 40 px, at a wall (first hit, pressed, corner) or far from any; grouped by number of pictures."""
    G, seed, wall = {1: [], 2: [], 3: []}, [], []; old = []
    for f in sorted((H / "out").glob("pressed_0.5_*.json")):
        if not keep(int(f.stem.split("_")[-1])): continue
        rows = json.load(open(f)); w = torch.load(H.parent / f"original/out/windows_{f.stem[8:]}.pt", weights_only=False); L = w["L"].cuda(); assert len(rows) == len(w["win"])
        for r, x in zip(rows, w["win"]):
            if 15 <= r[2] < 40 and r[1] in (0, 2, 3, 4): G[len(x[0])].append((len(seed), *x)); seed.append(r[0]); wall.append(r[1] != 0); old.append(r[7])
    P = [([i[0] for i in g], torch.stack([i[1] for i in g]).cuda(), torch.stack([i[2] for i in g]).cuda(), torch.tensor(np.array([i[4] for i in g]), dtype=torch.float32).cuda()) for g in G.values() if g]
    return P, np.array(seed), np.array(wall), np.array(old), L

SAID, MUTE, MEAN = {}, set(), {}
def hook(l):
    def go(_, a):
        x = a[0]; T = x.shape[1]
        if (l, T) not in MEAN: SAID[l, T] = x; return
        if any(q == l for q, _ in MUTE):
            x = x.clone()
            for q, h in MUTE:
                if q == l: x[..., h*D:(h+1)*D] = MEAN[l, T][:, h*D:(h+1)*D]
            return (x,)
    return go
for l, o in enumerate(outs): o.register_forward_pre_hook(hook(l))

@torch.inference_mode()
def error(data, mute=()):
    P, seed, _, _, L = data; MUTE.clear(); MUTE.update(mute); e = np.zeros(len(seed))
    for idx, z, a, p1 in P: g = m.predict(z, m.action_encoder(a))[:, -1]; e[idx] = (where.corners(rd(g), L) - where.corners(where.target(p1), L)).norm(dim=-1).mean(-1).cpu().numpy()
    return e

def span(d, seed, on, rng=np.random.default_rng(0)):
    """Mean and its 95% range, drawing whole scenes."""
    ids = np.unique(seed[on]); by = np.array([[d[on & (seed == i)].sum(), (on & (seed == i)).sum()] for i in ids]); b = by[rng.integers(0, len(ids), (2000, len(ids)))].sum(1); a, c = np.percentile(b[:, 0] / b[:, 1], (2.5, 97.5)); return f"{d[on].mean():+5.1f} ({a:+.1f} to {c:+.1f})"

A, B = load(lambda s: s < 102000), load(lambda s: s >= 102000)
a0 = error(A); MEAN.update({k: x.mean(0) for k, x in SAID.items()}); assert len(MEAN) == 3 * N; b0 = error(B)
print(f"check: same error as pressed.py, largest difference {max(np.abs(a0 - A[3]).max(), np.abs(b0 - B[3]).max()):.3f} px")
for n, X, e in (("choose", A, a0), ("confirm", B, b0)): print(f"{n}: wall {e[X[2]].mean():.1f} px ({X[2].sum()} pushes), far {e[~X[2]].mean():.1f} px ({(~X[2]).sum()})")
heads = [(l, h) for l in range(N) for h in range(K)]
if __name__ == "__main__":
    EA = np.array([error(A, [x]) - a0 for x in heads]); EB = np.array([error(B, [x]) - b0 for x in heads])
    wa, fa, wb, fb = EA[:, A[2]].mean(1), EA[:, ~A[2]].mean(1), EB[:, B[2]].mean(1), EB[:, ~B[2]].mean(1); c = lambda x, y: np.corrcoef(x, y)[0, 1]
    print(f"does the map repeat on new scenes (1 = exactly): wall {c(wa, wb):.2f}, far {c(fa, fb):.2f}, wall minus far {c(wa - fa, wb - fb):.2f};  wall and far maps alike {c(wa, fa):.2f}")
    print("\nworse by, px, wall/far, first scene set"); [print(f"layer {l}: " + " ".join(f"{wa[l*K+h]:+4.1f}/{fa[l*K+h]:+4.1f}" for h in range(K))) for l in range(N)]
    for title, order in (("matters most anywhere", np.argsort(-(wa + fa))), ("matters more at walls than far", np.argsort(-(wa - fa))), ("matters more far than at walls", np.argsort(wa - fa)), ("silencing it helps at walls", np.argsort(wa))):
        print(f"\n{title}: chosen on the first set, measured on the new one")
        for i in order[:6]: print(f"  {heads[i][0]}.{heads[i][1]:<3d} wall {span(EB[i], B[1], B[2])}   far {span(EB[i], B[1], ~B[2])}")
    print("\nseveral silenced together, new scenes"); rng = np.random.default_rng(1)
    for title, order in (("wall heads", np.argsort(-(wa - fa))), ("heads that hurt at walls", np.argsort(wa)), ("random", rng.permutation(96)), ("random", rng.permutation(96)), ("random", rng.permutation(96))):
        for n in (3, 8): e = error(B, [heads[i] for i in order[:n]]) - b0; print(f"  {n} {title:26s} wall {span(e, B[1], B[2])}   far {span(e, B[1], ~B[2])}")
