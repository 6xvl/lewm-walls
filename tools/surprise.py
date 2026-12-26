"""Can a frozen model get better by remembering its own surprises, with no training?
After each push it stores the situation and how wrong its guess was. On a new push it looks up the most similar ones and corrects its guess.
board = situations compared by the model's own code (where things are on the board).
body  = compared as seen from the block: dot, moves and nearby walls, all turned into the block's own view, read from the code with where.py.
told = the surprise uses the game's true end position. seen = it uses only what the model's own eyes report from the next picture, read with the
same reader as the guess, so the reader's habits cancel out and nothing from outside is needed. Both are scored on the true position.
Memory and all settings come from scenes below 102000; results are on new scenes.   python surprise.py HOME"""
import contextlib, io, itertools, runpy, sys
import numpy as np, torch
import where
sys.argv = [sys.argv[0], sys.argv[1], "unused"]
src = open(__file__.replace("surprise.py", "lens.py"), encoding="utf8").read().split("\n_, S = run(A, keep=True)")[0]; g = {"__name__": "lens"}; exec(compile(src, "lens.py", "exec"), g)   # its loader and model, without the report
A, B, L, run = g["A"], g["B"], g["L"], g["run"]
rot = lambda v, c, s: torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)   # board to block view
wrap = lambda d: (d + torch.pi) % (2 * torch.pi) - torch.pi
def facts(data):
    P, info, _ = data; n = len(info); Y = run(data); F = {k: torch.zeros(n, d).cuda() for k, d in (("code", 192), ("move", 10), ("dot", 2), ("bmove", 10), ("walls", 16))}; T, R = torch.zeros(n, 6).cuda(), torch.zeros(n, 2).cuda()
    for idx, z, a, _, p1 in P:
        y = g["rd"](z[:, -1]); h = torch.nn.functional.normalize(y[:, 4:6], dim=-1); c, s = h[:, 0], h[:, 1]; mv = a[:, -1].reshape(len(a), 5, 2); K = where.corners(y, L)
        gap = torch.stack([K[..., 0] - 7, K[..., 1] - 7, 504 - K[..., 0], 504 - K[..., 1]], -1); near = (1 - gap.clamp(min=0) / 40).clamp(min=0); N = torch.tensor([[-1., 0], [0, -1], [1, 0], [0, 1]]).cuda()
        F["code"][idx], F["move"][idx], F["dot"][idx] = z[:, -1], a[:, -1], rot(y[:, :2] - y[:, 2:4], c, s); F["bmove"][idx] = rot(mv, c[:, None], s[:, None]).flatten(1); F["walls"][idx] = rot(near @ N, c[:, None], s[:, None]).flatten(1); T[idx] = where.target(p1); R[idx] = h
    return F, Y, T, R
def angle(y): return torch.atan2(y[:, 5], y[:, 4])
FA, YA, TA, RA = facts(A); FB, YB, TB, RB = facts(B)
def seen(keep):   # reading of the true next picture, in the order of lens.py's list
    import json; Z = []
    for q in sorted((g["ORI"] / "out").glob("pressed_0.5_*.json")):
        if keep(int(q.stem.split("_")[-1])): Z += [x[4] for r, x in zip(json.load(open(q)), torch.load(g["ORI"] / f"out/windows_{q.stem[8:]}.pt", weights_only=False)["win"]) if r[1] != 5]
    return g["rd"](torch.stack(Z).cuda())
VA, VB = seen(lambda s: s < 102000), seen(lambda s: s >= 102000); assert len(VA) == len(YA) and len(VB) == len(YB)
scale = {k: v.std(0).mean() * v.shape[1] ** .5 for k, v in FA.items()}; f = lambda F, k: F[k] / scale[k]
def surprise(Y, T, R, view): d = (T[:, 2:4] - Y[:, 2:4]) * 128; return torch.cat([rot(d, R[:, 0], R[:, 1]) if view else d, wrap(angle(T) - angle(Y))[:, None]], -1)
def fix(Y, R, s, view):
    d = rot(s[:, :2], R[:, 0], -R[:, 1]) if view else s[:, :2]; t = angle(Y) + s[:, 2]; return torch.cat([Y[:, :2], Y[:, 2:4] + d / 128, t.cos()[:, None], t.sin()[:, None]], -1)
def look(Q, M, W, S, k, soft, keys):
    D = sum(w * torch.cdist(f(Q, x), f(M, x)) ** 2 for w, x in zip(W, keys)); d, i = D.topk(k, largest=False); w = torch.softmax(-d / (soft * D.median()), -1); return (w[..., None] * S[i]).sum(1), w, i
err = lambda Y, T: (where.corners(Y, L) - where.corners(T, L)).norm(dim=-1).mean(-1)
sub = lambda F, k: {x: v[k] for x, v in F.items()}
def groups(info): k = (info[:, 2] >= 15) & (info[:, 2] < 40); return k & np.isin(info[:, 1], (2, 3, 4)), k & (info[:, 1] == 0)
def span(d, scene, on, rng=np.random.default_rng(0)):
    ids = np.unique(scene[on]); by = np.array([[d[on & (scene == i)].sum(), (on & (scene == i)).sum()] for i in ids]); b = by[rng.integers(0, len(ids), (2000, len(ids)))].sum(1); return "{:+.1f} ({:+.1f} to {:+.1f})".format(d[on].mean(), *np.percentile(b[:, 0] / b[:, 1], (2.5, 97.5)))
wall, far = groups(B[1]); scene = B[1][:, 0]; e0 = err(YB, TB).cpu().numpy(); P0 = torch.zeros(len(scene), 5).cuda()
for idx, _, _, p, _ in B[0]: P0[idx] = p
turn = lambda Y: torch.rad2deg(wrap(angle(Y) - P0[:, 4])).cpu().numpy(); tt = turn(TB)
def share(Y, on): k = on & (np.abs(tt) > 5); return (turn(Y)[k] * tt[k]).sum() / (tt[k] ** 2).sum()
print(f"memory: {len(YA)} pushes; new scenes: {wall.sum()} wall, {far.sum()} far pushes"); print(f"{'frozen model':30s} wall {e0[wall].mean():5.1f} px, turn {share(YB, wall):4.0%}   far {e0[far].mean():5.1f} px, turn {share(YB, far):4.0%}")
tr = A[1][:, 0] % 5 != 0; q = torch.tensor(~tr).cuda(); t = torch.tensor(tr).cuda()
floor = (where.corners(VB, L) - where.corners(TB, L)).norm(dim=-1).mean(-1).cpu().numpy(); print(f"{'reader on the true picture':30s} wall {floor[wall].mean():5.1f} px              far {floor[far].mean():5.1f} px")
for (name, keys, view), (how, GA) in itertools.product((("board memory", ("code", "move"), False), ("body memory", ("dot", "bmove", "walls"), True)), (("told", TA), ("seen", VA))):
    name += ", " + how; S = surprise(YA, GA, RA, view); best = None
    for W in itertools.product((.3, 1, 3), repeat=len(keys) - 1):
        for k, soft, amount in itertools.product((8, 32, 128), (.03, .1, .5), (.5, 1)):
            s, _, _ = look(sub(FA, q), sub(FA, t), (1, *W), S[t], k, soft, keys); e = err(fix(YA[q], RA[q], amount * s, view), GA[q]).mean().item()
            if best is None or e < best[0]: best = (e, (1, *W), k, soft, amount)
    _, W, k, soft, amount = best; s, w, i = look(FB, FA, W, S, k, soft, keys); Y = fix(YB, RB, amount * s, view); e = err(Y, TB).cpu().numpy()
    mix = S[torch.randperm(len(S), generator=torch.Generator().manual_seed(0)).cuda()]; e_mix = err(fix(YB, RB, amount * (w[..., None] * mix[i]).sum(1), view), TB).cpu().numpy()
    print(f"{name:30s} wall {e[wall].mean():5.1f} px, turn {share(Y, wall):4.0%}   far {e[far].mean():5.1f} px, turn {share(Y, far):4.0%}   better by: wall {span(e0 - e, scene, wall)}, far {span(e0 - e, scene, far)}   settings {best[1:]}")
    print(f"{'  same, memories shuffled':30s} wall {e_mix[wall].mean():5.1f} px   far {e_mix[far].mean():5.1f} px")
    eA = err(YA, GA); doubt = (w * eA[i]).sum(1).cpu().numpy(); rank = lambda x: x.argsort().argsort()
    for n, on in (("all pushes", np.ones(len(e0), bool)), ("wall pushes only", wall)): d = doubt[on]; hi = d >= np.quantile(d, .8); lo = d <= np.quantile(d, .2); print(f"    doubt from memory, {n}: link with real error {np.corrcoef(rank(d), rank(e0[on]))[0, 1]:.2f}; real error of the most doubted fifth {e0[on][hi].mean():.1f} px, least doubted {e0[on][lo].mean():.1f} px")
    for n in (100, 400, 1600): j = torch.randperm(len(S), generator=torch.Generator().manual_seed(1))[:n].cuda(); s2, _, _ = look(FB, sub(FA, j), W, S[j], min(k, n), soft, keys); e2 = err(fix(YB, RB, amount * s2, view), TB).cpu().numpy(); print(f"    with only {n} memories: wall {e2[wall].mean():.1f} px, far {e2[far].mean():.1f} px")
