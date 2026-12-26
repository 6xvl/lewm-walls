"""Small top-up training for LeWorldModel: do wall examples repair its wall guesses?
The eyes (encoder, projector) stay frozen, so codes and scores stay comparable and the official loss is just the prediction part.
Arms, same number of windows and steps:  wall = half wall contact, half open space;  open = open space only (control).
  python topup.py collect wall|open FIRST_SEED N     play new scenes and save their codes
  python topup.py demos                              codes of replayed human demonstrations (only for checking)
  python topup.py demos train|check PART             round two: whole demonstrations split, 4 of 5 to train on, 1 of 5 only to check
  python topup.py train wall|open|wallmix|openmix SEED               writes data/topup/ARM_SEED/hf_pusht
  python topup.py verdict [mix] SEED...                    after pressed.py run on every model (LEWM_HOME=its folder)
Rule fixed before training, on pressed.py in px (same pushes for every model), training speed, block moved 15 to 40 px:
  contact = first hit, already pressed and corner together.  extra = (guess - reader error at contact) - (guess - reader error far
  away), original model.  removed = drop in guess error at contact against the original model (far away does not enter).
  Data was the cause if, with every training seed, 'wall' removes at least half of extra and more than 'open' with that seed, while
  the errors far away and on the human demonstrations get at most 10% worse.  'verdict' computes exactly this.
  Round two (mix), because round one made the human check twice as bad: each arm keeps its 12000 windows and adds 6000 human ones,
  with 6000 steps so each window is seen as often. Same rule, but the human check uses only demonstrations left out of this training.
  Pushes and windows where the block is shoved more than 5 px into a wall (a game glitch) are left out of training and of the rule.
"""
import json, shutil, sys
import numpy as np, torch
import try_lewm as T
from why_fail import code
HOME = T.Path("data"); OUT = HOME / "topup"

def corners(e): return np.array([e.block.local_to_world(p) for sh in e.block.shapes for p in sh.get_vertices()])
def gaps(e): v = corners(e); return np.r_[v.min(0) - 7, 504 - v.max(0)]

def start(e, rng, wall):
    """A legal random start: block at a wall or in a corner, or in the middle of the board."""
    while True:
        s = np.array([256, 256, 256, 256, rng.uniform(0, 2*np.pi), 0, 0.]); s[:2] = (30, 30); e.reset(seed=0, options={"state": s}); g = gaps(e)
        if wall:
            shift = rng.uniform(-g[:2], g[2:]); ax = rng.integers(2)
            for a in ((0, 1) if rng.random() < .5 else (ax,)): gap = rng.uniform(.5, 25); shift[a] = gap - g[a] if rng.random() < .5 else g[a+2] - gap
        else: shift = rng.uniform(-90, 90, 2)
        s[2:4] += shift; r, th = rng.uniform(50, 110), rng.uniform(0, 2*np.pi); s[:2] = s[2:4] + r * np.array([np.cos(th), np.sin(th)])
        if (s[:2] < 25).any() or (s[:2] > 486).any(): continue
        e.reset(seed=0, options={"state": s})
        if min(sh.point_query(tuple(e.agent.position)).distance for sh in e.block.shapes) > 17 and gaps(e).min() > 0: return

def play(e, act, steps=50):
    """Play and return pictures every 5 steps, moves, and the smallest wall gap in each 5-step block."""
    pics, acts, G = [T.pic(e)], [], [gaps(e).min()]
    for t in range(steps):
        a = act(t); e.step(a); acts.append(a); G.append(gaps(e).min())
        if t % 5 == 4: pics.append(T.pic(e))
    return pics, np.array(acts), [min(G[5*k:5*k+6]) for k in range(steps // 5)]

def model(p=HOME / "hf_pusht"): return T.load_pretrained(str(p)).cuda().eval().requires_grad_(False)
def save(name, rows): torch.save({"z": torch.stack([r[0] for r in rows]), "a": torch.stack([r[1] for r in rows]), "gap": torch.tensor([r[2] for r in rows])}, OUT / name)

def error(m, z, a):
    """One 5-step guess from up to 3 pictures: total error divided by total real change."""
    with torch.inference_mode():
        p = torch.cat([m.predict(z[i:i+512, :3], m.action_encoder(a[i:i+512, :3])) for i in range(0, len(z), 512)])
    return ((p - z[:, 1:]).pow(2).sum() / (z[:, :-1] - z[:, 1:]).pow(2).sum()).item()

def windows(files, hit):
    """Windows of 4 codes and 3 moves; hit=True keeps clean wall contact, False those without any; glitches are dropped."""
    Z, A = [], []
    for f in files:
        d = torch.load(f)
        for i in range(d["z"].shape[1] - 3):
            g = d["gap"][:, i:i+3].amin(1); k = (g < 1.5) & (g > -5) if hit else g >= 1.5; Z.append(d["z"][k, i:i+4]); A.append(d["a"][k, i:i+3])
    return torch.cat(Z).cuda(), torch.cat(A).cuda()

def check(mix): return windows(sorted(OUT.glob("human_check_*.pt")) if mix else [OUT / "demos.pt"], False)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); cmd = sys.argv[1]
    if cmd in ("collect", "demos"):
        e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; m = model(); rows = []
        if cmd == "collect":
            kind, first, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
            for sd in range(first, first + n):
                rng = np.random.default_rng(sd); T.SPEED = rng.choice([.2, .5]); start(e, rng, kind == "wall"); e.__dict__.pop("_aim", None)
                pics, acts, hit = play(e, lambda t: T.clumsy(e, rng)); rows.append((code(m, pics).cpu(), torch.from_numpy(T.moves(acts)).float(), hit))
            save(f"{kind}_{first}.pt", rows)
        else:
            import zarr
            r = zarr.open(str(HOME / "demos/pusht/pusht/pusht_cchi_v7_replay.zarr"), mode="r"); S, A = np.asarray(r["data/state"]), np.asarray(r["data/action"]); b = 0
            part = sys.argv[2:]                                # none, or: train|check PART (parts 0 to 3 run side by side)
            for ep, end in enumerate(np.asarray(r["meta/episode_ends"])):
                use = not part or ((ep % 5 == 4) == (part[0] == "check") and ep // 5 % 4 == int(part[1]))
                for t0 in range(b, end - 26, 50 if not part else 8) if use else ():
                    e.reset(seed=0, options={"state": np.r_[S[t0], 0, 0]})
                    pics, acts, hit = play(e, lambda t: (A[t0 + t] - np.array(e.agent.position)) / 100, 25); rows.append((code(m, pics).cpu(), torch.from_numpy(T.moves(acts)).float(), hit))
                b = end
            save(f"human_{part[0]}_{part[1]}.pt" if part else "demos.pt", rows)
        print(cmd, sys.argv[2:], len(rows), "scenes, 5-step blocks at a wall:", round(float(np.mean([np.array(r[2]) < 1.5 for r in rows])), 3))
    elif cmd == "verdict":
        def rows(home): return np.array(sum((json.load(open(f)) for f in sorted((home / "out").glob("pressed_0.5_*.json"))), []))
        def px(X): k = (X[:, 2] >= 15) & (X[:, 2] < 40); c, f = k & np.isin(X[:, 1], (2, 3, 4)), k & (X[:, 1] == 0); return X[c, 7].mean(), X[c, 8].mean(), X[f, 7].mean(), X[f, 8].mean(), c.sum(), f.sum()
        mix = sys.argv[2:3] == ["mix"]; arms = ("wallmix", "openmix") if mix else ("wall", "open"); X0 = rows(HOME); gc, rc, gf, rf, nc, nf = px(X0); extra = (gc - rc) - (gf - rf); demo = check(mix); d0 = error(model(), *demo); good = []
        print(f"original: contact {gc:.1f} px ({nc} pushes), far {gf:.1f} px ({nf}), extra {extra:.1f} px, human demonstrations {d0:.3f}")
        for seed in sys.argv[3 if mix else 2:]:
            res = {}
            for arm in arms:
                h = OUT / f"{arm}_{seed}"; X = rows(h); assert len(X) == len(X0) and np.array_equal(X[:, :3], X0[:, :3]), "different pushes"
                c, _, f, _, _, _ = px(X); dm = error(model(h / "hf_pusht"), *demo); res[arm] = (gc - c, f / gf, dm / d0)
                print(f"{arm} {seed}: contact {c:.1f} px, removed {gc-c:+.1f} px = {100*(gc-c)/extra:.0f}% of extra; far {f:.1f} px (x{f/gf:.2f}); human demonstrations {dm:.3f} (x{dm/d0:.2f})")
            w = res[arms[0]]; good.append(w[0] >= extra / 2 and w[0] > res[arms[1]][0] and w[1] <= 1.1 and w[2] <= 1.1)
        print("PASS, data was the cause" if good and all(good) else "NOT PASSED", good)
    else:
        arm, seed = sys.argv[2], int(sys.argv[3]); steps, bs, n = 4000, 128, 12000; torch.manual_seed(seed)
        W, O = windows(sorted(OUT.glob("wall_[0-9]*.pt")), True), windows(sorted(OUT.glob("open_[0-9]*.pt")), False)
        pick = lambda D, k: [x[torch.randperm(len(D[0]), generator=torch.Generator().manual_seed(seed))[:k].cuda()] for x in D]
        assert len(W[0]) >= n // 2 and len(O[0]) >= n, (len(W[0]), len(O[0]))
        parts = [pick(W, n // 2), pick(O, n // 2)] if arm.startswith("wall") else [pick(O, n)]; Z, A = (torch.cat(x) for x in zip(*parts))
        if arm.endswith("mix"): H = pick(windows(sorted(OUT.glob("human_train_*.pt")), False), 6000); assert len(H[0]) == 6000; Z, A, steps = torch.cat([Z, H[0]]), torch.cat([A, H[1]]), 6000
        demo = check(arm.endswith("mix")); m = model(); before = error(m, *demo)
        P = [p for k in (m.predictor, m.action_encoder, m.pred_proj) for p in k.requires_grad_(True).parameters()]
        m.predictor.train(); opt = torch.optim.AdamW(P, lr=5e-5, weight_decay=1e-3); tot = 0.
        for i in range(steps):
            j = torch.randint(len(Z), (bs,), device="cuda")
            with torch.autocast("cuda", torch.bfloat16): loss = (m.predict(Z[j, :3], m.action_encoder(A[j])) - Z[j, 1:]).pow(2).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.0); opt.step(); tot += loss.item()
            if (i + 1) % 1000 == 0: print(f"{arm} {seed} step {i+1} loss {tot/1000:.4f}", flush=True); tot = 0.
        m.eval(); print(f"{arm} {seed}: {len(Z)} windows; human demonstrations error/change {before:.3f} -> {error(m, *demo):.3f}")
        d = OUT / f"{arm}_{seed}/hf_pusht"; d.mkdir(parents=True, exist_ok=True); (d.parent / "out").mkdir(exist_ok=True)
        shutil.copy(HOME / "hf_pusht/config.json", d); torch.save(m.state_dict(), d / "weights.pt")
