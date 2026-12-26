"""What the parts of the predictor carry, for calder's label command: the 96 attention heads, and the 300 MLP units needed at walls but not far (chosen
as in mlps.py). Cases = the pushes saved for heads.py: names are chosen on the first scene set and tested on new scenes. Answer = the guessed code.
Facts are linked (a block near a wall is also far from the middle), so read the "as good" column too.
  LEWM_HOME=.../topup/heads/original python calder.py label jobs.py OUT.json
To compare another model part by part, add SAME_AS=OUT.json of the first: the same units are labelled, and the ones only the new model picks come as a
third group. Scenes and swaps are the same in every run.
With TEAMS=1 whole teams are tested instead of single parts: every layer's heads, its MLP and both, all heads, all MLPs, the wall units together and random
units as a control. "state" is all the model knows about the newest picture going into a layer. Two facts are added that the model can't see but should
work out: how the block really moved and how far it really turned."""
import contextlib, io, json, os, runpy, sys
import numpy as np, torch
D, W, MOST = 64, 2048, 400      # MOST = pushes used per number of pictures
TEAMS = bool(os.environ.get("TEAMS")); KINDS = ("head", "wall unit", "new wall unit")

def study():
    here = os.path.dirname(os.path.abspath(__file__)); argv, sys.argv = sys.argv, [os.path.join(here, "mlps.py"), os.environ["LEWM_HOME"]]
    with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(sys.argv[0])
    sys.argv = argv; import where; from remember import rot, WALL
    A, B, m, rd, START, gaps, w, f = (g[k] for k in ("A", "B", "m", "rd", "START", "gaps", "w", "f")); LAY = m.predictor.transformer.layers; radius = A[4].pow(2).sum(-1).mean().sqrt()
    def facts(S, a):
        p = S["p"]; c, s = p[:, 4].cos(), p[:, 4].sin(); mv = a[:, -1].reshape(len(a), 5, 2).mean(1); near = (1 - gaps(S["c"]).clamp(min=0) / 40).clamp(min=0); side = p[:, :2] - p[:, 2:4]
        return {"block place": p[:, 2:4], "block angle": torch.stack([c, s], -1), "dot place": p[:, :2], "move": mv, "move size": mv.norm(dim=-1), "gap to walls": near, "dot seen from block": rot(side, c, s),
                "move seen from block": rot(mv, c, s), "walls seen from block": rot(near @ torch.tensor(WALL).cuda(), c, s), "dot to block distance": side.norm(dim=-1)}
    def cases(data, seed):
        out, rng = [], np.random.default_rng(seed)
        for idx, z, a, p1 in data[0]:
            j = np.sort(rng.permutation(len(idx))[:MOST]); t = torch.tensor(j).cuda(); S = {k: v[t] for k, v in START[id(data)][len(z[0])].items()}; F = facts(S, a[t])
            if TEAMS: turn = p1[t, 4] - S["th"]; F |= {"true shift": p1[t, 2:4] - S["xy"], "true turn": (turn + torch.pi) % (2 * torch.pi) - torch.pi}
            out.append(((z[t], a[t]), F, data[1][np.array(idx)[j]]))
        return out
    def effect(new, old):
        """What changes in the guess, px: where the dot is, where the block is, how it is turned."""
        y, x = rd(new), rd(old); turn = torch.atan2(y[:, 5], y[:, 4]) - torch.atan2(x[:, 5], x[:, 4]); turn = (turn + torch.pi) % (2 * torch.pi) - torch.pi
        return {"dot": (y[:, :2] - x[:, :2]).norm(dim=-1) * 128, "block": (y[:, 2:4] - x[:, 2:4]).norm(dim=-1) * 128, "turn": turn.abs() * radius}
    board, own = ("left to right", "top to bottom"), ("along its bar", "along its stem"); axes = {"true shift": board, "block place": board, "block angle": ("cos", "sin"), "dot place": board, "move": board, "gap to walls": tuple(f"near the {x} wall" for x in ("left", "top", "right", "bottom")), **{f"{x} seen from block": own for x in ("dot", "move", "walls")}}
    parts = {f"{l}.{h}": (LAY[l].attn.to_out[0], range(h * D, (h + 1) * D)) for l in range(6) for h in range(16)}; kind = {p: KINDS[0] for p in parts}
    own = ["%d:%d" % divmod(int(i), W) for i in np.argsort(-(w - np.abs(f)))[:300]]; first = os.environ.get("SAME_AS"); same = [r["part"] for r in json.load(open(first)) if r["group"] == KINDS[1]] if first else own
    for p in dict.fromkeys(same + own): l, u = map(int, p.split(":")); parts[p] = (LAY[l].mlp.net[4], [u]); kind[p] = KINDS[1 if p in same else 2]
    if TEAMS:
        units = lambda ids: [(LAY[l].mlp.net[4], [u for q, u in ids if q == l]) for l in range(6) if any(q == l for q, _ in ids)]; listed = lambda k: [tuple(map(int, p.split(":"))) for p in parts if kind[p] == k]; rng = np.random.default_rng(2)
        H, M = [(x.attn.to_out[0], range(16 * D)) for x in LAY], [(x.mlp.net[4], range(W)) for x in LAY]; mine = [tuple(map(int, p.split(":"))) for p in own]
        teams = {"layer": {**{f"heads {l}": [H[l]] for l in range(6)}, **{f"MLP {l}": [M[l]] for l in range(6)}, **{f"layer {l}": [H[l], M[l]] for l in range(6)}}, "state": {f"state {l}": [(LAY[l], range(192))] for l in range(6)}, "all": {"all heads": H, "all MLPs": M},
                 "units": {"wall units": units(listed(KINDS[1])), "own wall units": units(mine), "top 30 own": units(mine[:30]), **{f"random 300 {c}": units([divmod(int(i), W) for i in rng.permutation(6 * W)[:300]]) for c in "ab"}}}
        parts = {p: x for g in teams.values() for p, x in g.items()}; kind = {p: k for k, g in teams.items() for p in g}
    return dict(parts=parts, groups=kind, axes=axes, run=lambda z, a: m.predict(z, m.action_encoder(a))[:, -1], choose=cases(A, 0), test=cases(B, 1), effect=effect)
