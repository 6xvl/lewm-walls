"""Which wall moment does LeWorldModel guess badly?  5-step guesses from real pictures, split by what the block does.
Only steps where the dot pushes and the block really moves 3 px or more, compared at similar real movement.
The score is in PIXELS: where.py reads the block's corners out of the guessed code. Errors in the code itself mislead, because the
code changes less for the same movement near walls. 'reader' is the error left when reading the TRUE next picture: the floor.
'through the wall': the game lets a hard push shove the block into the wall; more than 5 px is a glitch and is kept apart.
  python pressed.py run SPEED FIRST_SEED N [HOME...]   (several model folders: each scene is played once)   |   python pressed.py show"""
import json, sys
import numpy as np, torch
import try_lewm as T
KINDS = ("far (>60 px)", "near, no touch", "first hit", "already pressed", "corner", "through the wall")
if sys.argv[1] == "run":
    import gymnasium as gym
    from why_fail import code, d
    import where
    sp, first, n = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); T.SPEED = sp
    homes = [T.Path(h) for h in sys.argv[5:]] or [T.DATA]; M = [T.load_pretrained(str(h / "hf_pusht")).cuda().eval().requires_grad_(False) for h in homes]; m = M[0]
    eyes = lambda x: [v for k, v in x.state_dict().items() if k.startswith(("encoder.", "projector."))]; assert all(torch.equal(a, b) for x in M for a, b in zip(eyes(m), eyes(x))), "these models see differently"
    e = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; e.reset(seed=0); outs, win, rd, L = [[] for _ in M], [], where.reader(), where.shape(e)
    def gaps():
        v = np.array([e.block.local_to_world(p) for sh in e.block.shapes for p in sh.get_vertices()]); return np.r_[v.min(0) - 7, 504 - v.max(0)]
    def pixels(p, z1, o0, o1):
        """Guess error, reader floor, real corner movement, share of that movement in the guess, in px."""
        a, b = (where.corners(where.target(torch.tensor(o, dtype=torch.float32).cuda()), L) for o in (o0, o1)); g, f = where.corners(rd(p), L), where.corners(rd(z1), L)
        return [(g - b).norm(dim=-1).mean().item(), (f - b).norm(dim=-1).mean().item(), (b - a).norm(dim=-1).mean().item(), (((g - a) * (b - a)).sum() / (b - a).pow(2).sum()).item()]
    for sd in range(first, first + n):
        s = T.situation(e, sd); e.reset(seed=sd, options={"state": s["s"]}); G, P, D = [gaps()], [e._get_obs()], []
        for a in s["acts"]:
            e.step(a); G.append(gaps()); P.append(e._get_obs()); D.append(min(sh.point_query(tuple(e.agent.position)).distance for sh in e.block.shapes) < 17)
        G, P = np.array(G), np.array(P); z = code(m, s["frames"][::5]); a = torch.from_numpy(T.moves(s["acts"])).float()[None].cuda()
        for k in range(5):
            g = G[5*k:5*k+6]; px = float(np.linalg.norm(P[5*k+5, 2:4] - P[5*k, 2:4])); turn = abs(np.degrees((P[5*k+5, 4] - P[5*k, 4] + np.pi) % (2*np.pi) - np.pi))
            if not any(D[5*k:5*k+5]) or px < 3: continue
            on = g < 1.5; kind = 5 if g.min() < -5 else 4 if (on.any(0).sum() > 1) else 3 if on[0].any() else 2 if on.any() else 1 if g.min() < 30 else 0 if g.min() > 60 else None
            if kind is None: continue
            h = max(0, k - 2)
            st = z[k+1] - z[k]; win.append((z[h:k+1].cpu(), a[0, h:k+1].cpu(), P[5*k], P[5*k+5], z[k+1].cpu()))
            for m, out in zip(M, outs):
                with torch.inference_mode(): p = m.predict(z[None, h:k+1], m.action_encoder(a[:, h:k+1]))[0, -1]
                out.append((sd, kind, px, float(turn), d(p, z[k+1]).item(), st.pow(2).sum().item(), (p - z[k]).dot(st).item(), *pixels(p, z[k+1], P[5*k], P[5*k+5])))
    if sys.argv[5:]: torch.save({"win": win, "L": L.cpu()}, homes[0] / f"out/windows_{sp}_{first}.pt")   # same order as the results, for heads.py
    for h, out in zip(homes, outs): json.dump(out, open(h / f"out/pressed_{sp}_{first}.json", "w"))
else:
    rng = np.random.default_rng(0)
    for sp in ("0.5", "0.2"):
        X = np.array(sum((json.load(open(f)) for f in sorted((T.DATA / "out").glob(f"pressed_{sp}_*.json"))), []))
        print(f"speed {sp}: {len(X)} pushes, all in px\n  {'kind':17s}{'moved':>9s}{'pushes':>8s}{'corners moved':>15s}{'guess error (95%)':>24s}{'reader':>8s}{'movement seen':>15s}")
        for lo, hi in ((3, 15), (15, 40), (40, 999)):
            for k, name in enumerate(KINDS):
                x = X[(X[:, 1] == k) & (X[:, 2] >= lo) & (X[:, 2] < hi)]
                if len(x) < 15: continue
                ids = np.unique(x[:, 0]); by = np.array([[x[x[:, 0] == i][:, 7].sum(), (x[:, 0] == i).sum()] for i in ids]); b = by[rng.integers(0, len(ids), (2000, len(ids)))].sum(1); a, c = np.percentile(b[:, 0] / b[:, 1], (2.5, 97.5))
                print(f"  {name:17s}{lo:4d}-{hi:<4d}{len(x):8d}{x[:, 9].mean():15.1f}{x[:, 7].mean():10.1f} ({a:.1f} to {c:.1f}){x[:, 8].mean():8.1f}{np.median(x[:, 10]):15.2f}")
