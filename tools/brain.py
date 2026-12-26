"""Direct probe: what is written in the guessing part after each of its six layers, whether or not it uses it?  lens.py translated the layers into the
model's own final guess and so missed anything stored in another form; here plain straight-line readers (ridge) are taught the TRUE answer from the numbers
at the newest picture, on the practice scenes of topup.py, and tested on the pushes of pressed.py (other scenes, block moved 15 to 40 px).
  wall near   distance from the block's edge to the nearest wall now, up to 100 px
  contact     whether the block touches a wall at the end of the push (within 5 px), among the wall pushes only (with the far ones it would mostly tell
              the two groups apart); 'distance now' = the same guessed from the true distance to the wall now alone
  turn        the real coming turn,  place  the real coming shift of the block
Rows: 'code + push' = the raw input without the model (what a straight line can get for free); 'in' = before layer 1; 1 to 6; 'guess' = the code it finally
hands to the planner. 'scrambled' = the same model with the numbers inside every weight table shuffled: what the layout alone gives.
A readable answer shows that it is there, not that the model uses it. A low score means no straight line finds it, not that it is absent.
Scores: explained = 1 - squared error / spread (100% = perfect, below 0 = worse than the average); contact: chance to rank a touching push above a
non-touching one (50% = coin). Shares as in see.py. Ranges 95%, drawing scenes.
  python brain.py read original|practised|scrambled OUT.pt      python brain.py show OUT.pt..."""
import sys
import numpy as np, torch
import see, topup as U, where
from teach import split
from blame import MODELS
SPOTS = ("code + push", "in", *map(str, range(1, 7)), "guess"); STRENGTH = (1e-4, 1e-3, 1e-2, 1e-1, 1)

def edge(p, L):
    c = where.corners(where.target(p[:, :5]), L); return torch.minimum((c.amin(-2) - 7).amin(-1), (504 - c.amax(-2)).amin(-1))
def answers(p0, p1, L): return torch.cat([edge(p0, L).clamp(-5, 100)[:, None] / 50, (edge(p1, L) < 5).float()[:, None], see.moved(p0, p1)[:, [2, 0, 1]]], 1)

@torch.inference_mode()
def inside(m, z, a):
    """Numbers at the newest picture at every spot, for padded steps."""
    S = {}; hooks = [m.predictor.transformer.layers[0].register_forward_pre_hook(lambda _, x: S.__setitem__("in", x[0][:, -1]))] + [l.register_forward_hook(lambda _, x, o, i=i: S.__setitem__(str(i + 1), o[:, -1])) for i, l in enumerate(m.predictor.transformer.layers)]; out = {}
    for h, i in split(z, a):
        for j in i.split(4096) if len(i) else ():
            S["guess"] = m.predict(z[j, 3-h:], m.action_encoder(a[j, 3-h:]))[:, -1]; S["code + push"] = torch.cat([z[j, -1], a[j, -1]], 1)
            for k, v in S.items(): out.setdefault(k, torch.zeros(len(z), v.shape[1], device="cuda"))[j] = v.float()
    [x.remove() for x in hooks]; return out

def reader(X, Y, held):
    """Straight line from X to Y; strength picked per answer on held scenes."""
    X, Y = X.double(), Y.double(); mx, my, sd = X[~held].mean(0), Y[~held].mean(0), X[~held].std(0) + 1e-6; A = (X[~held] - mx) / sd; C, D = A.T @ A, A.T @ (Y[~held] - my); I = torch.eye(len(C), device="cuda", dtype=torch.double) * len(A)
    W = [torch.linalg.solve(C + r * I, D) for r in STRENGTH]; e = torch.stack([(((X[held] - mx) / sd) @ w + my - Y[held]).pow(2).mean(0) for w in W]); w = torch.stack([W[b][:, k] for k, b in enumerate(e.argmin(0).tolist())], 1); return lambda T: (((T.double() - mx) / sd) @ w + my).float()

if __name__ == "__main__":
    if sys.argv[1] == "read":
        name = sys.argv[2]; m = U.model(MODELS["practised" if name == "practised" else "original"])
        if name == "scrambled":
            g = torch.Generator().manual_seed(0)
            with torch.no_grad(): [p.copy_(p.flatten()[torch.randperm(p.numel(), generator=g).to(p.device)].view_as(p)) for part in (m.predictor, m.action_encoder, m.pred_proj) for p in part.parameters()]
        W, zt, at, p0, p1, wall, seed, L = see.pushes(); z, a, q0, q1, held = see.practice(); X, T, Y = inside(m, z, a), inside(m, zt, at), answers(q0, q1, L)
        torch.save(dict(name=name, truth=answers(p0, p1, L).cpu().numpy(), wall=wall, seed=seed, read={k: reader(X[k], Y, held)(T[k]).cpu().numpy() for k in SPOTS}), sys.argv[3]); print(name, len(z), "practice steps,", len(zt), "test pushes", flush=True)
    else:
        for f in sys.argv[2:]:
            r = torch.load(f, weights_only=False); t, wall, seed = r["truth"], r["wall"], r["seed"]; ids, at = np.unique(seed, return_inverse=True); rng = np.random.default_rng(0); draws = rng.integers(0, len(ids), (400, len(ids))); rows = [np.nonzero(at == i)[0] for i in range(len(ids))]; draws = [np.concatenate([rows[i] for i in d]) for d in draws]
            def rank(g, y): o = g.argsort().argsort() + 1.; n = y.sum(); return (o[y].sum() - n * (n + 1) / 2) / (n * (~y).sum()) if 0 < n < len(y) else np.nan
            big = np.abs(t[:, 2]) > .5; share = lambda g, y: (g * y).sum() / (y ** 2).sum(); expl = lambda g, y: 1 - ((g - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            def line(fn): v = fn(np.arange(len(t))); q = np.nanpercentile([fn(d) for d in draws], (2.5, 97.5)); return f"{v:5.0%} ({q[0]:.0%} to {q[1]:.0%})"
            dist = line(lambda d: rank(-t[d[wall[d]], 0], t[d[wall[d]], 1] > .5)); print(f"\n{r['name']}: {wall.sum()} wall pushes, {(~wall).sum()} far; {(wall & big).sum()} wall turns over 5 degrees; {(wall & (t[:, 1] > .5)).sum()} wall pushes end touching; contact from distance now alone {dist}\n  {'':12s}{'wall near':>21s}{'contact':>21s}{'share wall turn':>22s}{'share far turn':>21s}{'wall place expl.':>22s}")
            for k in SPOTS:
                g = r["read"][k]; pick = lambda c: lambda d: share(g[d][c[d], 2], t[d][c[d], 2]); print(f"  {k:12s}" + "".join(f"{x:>21s}" for x in (line(lambda d: expl(g[d, 0], t[d, 0])), line(lambda d: rank(g[d[wall[d]], 1], t[d[wall[d]], 1] > .5)), line(pick(wall & big)), line(pick(~wall & big)), line(lambda d: 1 - ((g[d][wall[d], 3:] - t[d][wall[d], 3:]) ** 2).sum() / (t[d][wall[d], 3:] ** 2).sum()))))
