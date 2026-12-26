"""What do the predictor's six MLPs do at walls?  Uses the pushes saved for heads.py: units are chosen on the first scene set and checked on new scenes.
1 how the guess is wrong: block movement into the nearest wall, along it, and turning, guessed against true
2 the same with one MLP silenced (its average output instead)
3 the 2048 units inside each MLP: which matter for the error at walls (one backward pass estimates all of them, then the top ones are really
  silenced), and which single fact each unit follows best
  python mlps.py HOME      (as heads.py)"""
import contextlib, io, runpy, sys
import numpy as np, torch
import where
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(__file__.replace("mlps.py", "heads.py"))
A, B, m, rd, span, b0, a0 = (g[k] for k in ("A", "B", "m", "rd", "span", "b0", "a0")); LAY = m.predictor.transformer.layers; W = 2048
g["MUTE"].clear()
assert all(x.mlp.net[4].in_features == W for x in LAY)
UNIT, OUT, MU, MO, mode = {}, set(), {}, {}, {"keep": None, "grad": None}   # units silenced per layer, whole MLPs silenced, averages
def units(l):
    def go(_, a):
        x = a[0]; k = (l, x.shape[1])
        if mode["keep"] is not None: mode["keep"][k] = x.detach()
        if mode["grad"] is not None:
            if not x.requires_grad: x = x.detach().requires_grad_()
            else: x.retain_grad()
            mode["grad"][k] = x; return (x,)
        if l in UNIT: x = x.clone(); x[..., UNIT[l]] = MU[k][:, UNIT[l]]; return (x,)
    return go
def whole(l):
    def go(_, a, o):
        k = (l, o.shape[1])
        if k not in MO: MO[k] = o.detach().mean(0)
        elif l in OUT: return MO[k].expand_as(o)
    return go
for l, x in enumerate(LAY): x.mlp.net[4].register_forward_pre_hook(units(l)); x.mlp.register_forward_hook(whole(l))
def gaps(c): return torch.cat([c.amin(-2) - 7, 504 - c.amax(-2)], -1)   # left, top, right, bottom

def guess(data):
    """Per push: px error, and guessed and true (into the nearest wall, along it, turn in degrees); plus the facts for part 3."""
    P, seed, _, _, L = data; n = len(seed); E, G, R = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3))
    for idx, z, a, p1 in P:
        y = rd(m.predict(z, m.action_encoder(a))[:, -1]); t = where.target(p1); c0, c1 = START[id(data)][len(z[0])], where.corners(t, L)
        E[idx] = (where.corners(y, L) - c1).norm(dim=-1).mean(-1).cpu().numpy(); w = gaps(c1).argmin(-1); N = torch.tensor([[-1., 0], [0, -1], [1, 0], [0, 1]]).cuda()[w]; S = torch.stack([-N[:, 1], N[:, 0]], -1)
        for D, q in ((G, y), (R, t)):
            d = q[:, 2:4] * 128 + 256 - c0["xy"]; turn = torch.rad2deg(torch.atan2(q[:, 5], q[:, 4]) - c0["th"]); turn = (turn + 180) % 360 - 180
            D[idx] = torch.stack([(d * N).sum(-1), (d * S).sum(-1), turn], -1).cpu().numpy()
    return E, G, R
START = {}
for data, seeds in ((A, lambda s: s < 102000), (B, lambda s: s >= 102000)):   # where the block and dot really started
    rows = {1: [], 2: [], 3: []}
    import json
    for f in sorted((g["H"] / "out").glob("pressed_0.5_*.json")):
        if not seeds(int(f.stem.split("_")[-1])): continue
        for r, x in zip(json.load(open(f)), torch.load(g["H"].parent / f"original/out/windows_{f.stem[8:]}.pt", weights_only=False)["win"]):
            if 15 <= r[2] < 40 and r[1] in (0, 2, 3, 4): rows[len(x[0])].append(x[2][:5])
    START[id(data)] = {T: {"p": q, "xy": q[:, 2:4], "th": q[:, 4], "c": where.corners(where.target(q), data[4])} for T, v in rows.items() if v for q in [torch.tensor(np.array(v), dtype=torch.float32).cuda()]}
    for _, z, _, _ in data[0]: assert len(START[id(data)][len(z[0])]["p"]) == len(z)

with torch.inference_mode():
    mode["keep"] = {}; e, GA, RA = guess(A); assert np.abs(e - a0).max() < .01; MU.update({k: x.mean(0) for k, x in mode["keep"].items()}); ACT = {id(A): mode["keep"]}
    mode["keep"] = {}; e, GB, RB = guess(B); assert np.abs(e - b0).max() < .01; ACT[id(B)] = mode["keep"]; mode["keep"] = None
wb = B[2]; s = B[1]
def line(name, E, G):
    out = []
    for on in (wb, ~wb):
        big = on & (np.abs(RB[:, 2]) > 5); q = lambda j, k: (G[k, j] * RB[k, j]).sum() / (RB[k, j] ** 2).sum()   # guessed share of the true movement
        d = np.abs(G - RB)[on].mean(0); out.append(f"{E[on].mean():5.1f} | {q(0, on):5.0%} {q(1, on):5.0%} {q(2, big):5.0%} | {d[0]:4.1f} {d[1]:4.1f} {d[2]:4.1f}")
    print(f"  {name:12s} {out[0]}  ||  {out[1]}")
print(f"NEW SCENES, {wb.sum()} pushes at a wall || {(~wb).sum()} far.  error px | share of the true movement guessed: into wall, along, turn | error: into px, along px, turn degrees")
with torch.inference_mode():
    line("whole model", b0, GB)
    for l in range(6): OUT.add(l); E, G, _ = guess(B); line(f"no MLP {l}", E, G); OUT.clear()
    for n, on in (("wall", wb), ("far", ~wb)): print(f"  true movement, average size, {n}: into {np.abs(RB[on, 0]).mean():.1f} px, along {np.abs(RB[on, 1]).mean():.1f} px, turn {np.abs(RB[on, 2]).mean():.1f} degrees")

# 3a which units matter: gradient of the wall error times (average - actual output)
P, _, wa, _, L = A; score = {"wall": np.zeros((6, W)), "far": np.zeros((6, W))}
for idx, z, a, p1 in P:
    for n, on in (("wall", wa[idx]), ("far", ~wa[idx])):
        if not on.any(): continue
        j = torch.tensor(np.flatnonzero(on)).cuda(); mode["grad"] = {}
        (where.corners(rd(m.predict(z[j], m.action_encoder(a[j]))[:, -1]), L) - where.corners(where.target(p1[j]), L)).norm(dim=-1).mean(-1).sum().backward()
        for (l, T), x in mode["grad"].items(): score[n][l] += ((MU[l, T] - x.detach()) * x.grad).sum((0, 1)).cpu().numpy() / (wa if n == "wall" else ~wa).sum()
mode["grad"] = None; rng = np.random.default_rng(1)
@torch.inference_mode()
def off(ids):
    UNIT.clear(); [UNIT.setdefault(int(i) // W, []).append(int(i) % W) for i in ids]; E = guess(B)[0] - b0; UNIT.clear(); return f"wall {span(E, s, wb)}   far {span(E, s, ~wb)}"
w, f = score["wall"].ravel(), score["far"].ravel(); print("\nunits silenced together, new scenes, px worse")
for name, order in (("needed at walls", np.argsort(-w)), ("needed at walls, not far", np.argsort(-(w - np.abs(f)))), ("hurting at walls", np.argsort(w)), ("needed far", np.argsort(-f)), ("random", rng.permutation(6 * W)), ("random", rng.permutation(6 * W))):
    for n in (30, 300): print(f"  {n:4d} {name:26s} {off(order[:n])}   by layer {np.bincount(order[:n] // W, minlength=6)}")
print(f"  units needed at both: {len(set(np.argsort(-w)[:300]) & set(np.argsort(-f)[:300]))} of the top 300 (chance {300 * 300 / (6 * W):.0f})")

# 3b what each unit follows, on its last picture: strongest link with one fact on the first set, kept if it holds on the new one
FACTS = ("touching a wall", "gap to nearest wall", "block x", "block y", "block angle", "dot beside block", "move direction", "move size")
def facts(data):
    X = []
    for _, z, a, p1 in data[0]:
        S = START[id(data)][len(z[0])]; p = S["p"]; gp = gaps(S["c"]).amin(-1); mv = a[:, -1].reshape(len(a), 5, -1).mean(1)[:, :2]
        X.append(torch.stack([(gp < 1.5).float(), gp, p[:, 2], p[:, 3], p[:, 4].cos(), p[:, 4].sin(), p[:, 0] - p[:, 2], p[:, 1] - p[:, 3], mv[:, 0], mv[:, 1], mv.norm(dim=-1)], -1))
    return torch.cat(X)
GROUP = np.array([0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7]); nz = lambda x: (x - x.mean(0)) / (x.std(0, unbiased=False) + 1e-6); C = {}
for data in (A, B):
    F = nz(facts(data)); C[id(data)] = np.stack([(nz(torch.cat([ACT[id(data)][l, len(z[0])][:, -1] for _, z, _, _ in data[0]])).T @ F / len(F)).cpu().numpy() for l in range(6)])
ca, cb = C[id(A)], C[id(B)]; best = np.abs(ca).argmax(-1); val = np.take_along_axis(cb, best[..., None], -1)[..., 0] * np.sign(np.take_along_axis(ca, best[..., None], -1)[..., 0])
print(f"\nunits that follow one fact (link above 0.5 on new scenes too), per layer of {W}\n  {'layer':26s}" + "".join(f"{l:6d}" for l in range(6)))
for k, name in enumerate(FACTS): print(f"  {name:26s}" + "".join(f"{((GROUP[best[l]] == k) & (val[l] > .5)).sum():6d}" for l in range(6)))
print(f"  {'none that clearly':26s}" + "".join(f"{(val[l] <= .5).sum():6d}" for l in range(6)))
print("\nten units needed most at walls: layer.unit, what it follows, link on new scenes")
for i in np.argsort(-w)[:10]: l, u = divmod(int(i), W); print(f"  {l}.{u:<5d} {FACTS[GROUP[best[l, u]]]:22s} {val[l, u]:.2f}")
