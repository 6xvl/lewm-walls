"""How much does the training score care when a turn is forgotten?  The model is trained on one number: squared distance between its guessed code and the
code of the real next picture. Here the real next picture is drawn again with one thing left as it was before the push, everything else true:
  no turn = block's centre of gravity at its new place, old angle;  no shift = new angle, centre at its old place;  no dot = dot where it was;
  nothing = the old picture
The distance of its code from the real one is what forgetting exactly that costs.
  per 1000 px2 = cost for the same squared distance of the block's corners, so turns and shifts are compared at the same size: this shows whether the score
  sees turns less well. Own error = what the original model's real guesses cost; a small cost next to it does not by itself mean the turn is neglected,
  because separate errors don't hide each other in a squared score.
Test pushes: as in see.py, block touched and moved 15 to 40 px, not at a wall = more than 60 px away. Human play, not at a wall = any other gap: every 5-step piece of scenes cut from the human demonstrations, touching the block or not,
close to what the model was trained on (its own training set is much bigger and was not used). Moves are the players' real ones, not the model's.
A drawn picture may show what can't happen in the game (a block turned into a wall); only its code matters.
  python cost.py push|human OUT.pt      python cost.py show PUSH.pt HUMAN.pt"""
import sys
import numpy as np, torch
import topup as U, where
KINDS = ("no turn", "no shift", "no dot", "nothing")

def forget(kind, p0, p1, g):
    """True state p1 with one thing as it was in p0; g = the block's centre of gravity in its own frame."""
    r = lambda th: np.array([np.cos(th) * g[0] - np.sin(th) * g[1], np.sin(th) * g[0] + np.cos(th) * g[1]]); q = p1.copy()
    if kind == "no turn": q[2:4] += r(p1[4]) - r(p0[4]); q[4] = p0[4]
    elif kind == "no shift": q[2:4] = p0[2:4] + r(p0[4]) - r(p1[4])
    elif kind == "no dot": q[:2] = p0[:2]
    elif kind == "nothing": q = p0.copy()
    return q

def draw(e, s):
    """The picture for a state, set directly: no physics step, so nothing gets pushed apart."""
    e.block.angle = float(s[4]); e.block.position = tuple(map(float, s[2:4])); e.agent.position = tuple(map(float, s[:2]))
    e.space.reindex_shapes_for_body(e.block); e.space.reindex_shapes_for_body(e.agent); return U.T.pic(e)      # without this the old shapes are drawn
@torch.inference_mode()
def see(m, pics): return torch.cat([m.encode({"pixels": U.T.ready(pics[i:i+128])[:, None].cuda()})["emb"][:, 0] for i in range(0, len(pics), 128)]).float()
@torch.inference_mode()
def guess(m, z, a): return m.predict(z[None].cuda().float(), m.action_encoder(a[None].cuda()))[0, -1].float()

if __name__ == "__main__":
    if sys.argv[1] == "show":
        rng = np.random.default_rng(0)
        for title, f in (("TEST PUSHES", sys.argv[2]), ("HUMAN PLAY", sys.argv[3])):
            d = torch.load(f, weights_only=False); c, own, p0, p1, wall, seed, L = (d[k] for k in ("cost", "own", "p0", "p1", "wall", "seed", "L")); g = d["centre"]; turn = np.abs(np.degrees((p1[:, 4] - p0[:, 4] + np.pi) % (2*np.pi) - np.pi)); t = lambda p: torch.tensor(p, dtype=torch.float32)
            C1 = where.corners(where.target(t(p1)), L); off = {}
            for k in ("no turn", "no shift"): q = np.stack([forget(k, a, b, g) for a, b in zip(p0, p1)]); off[k] = (where.corners(where.target(t(q)), L) - C1).pow(2).sum(-1).mean(-1).numpy()
            ids, i = np.unique(seed, return_inverse=True); W = rng.integers(0, len(ids), (2000, len(ids)))
            def ratio(a, b, on=slice(None)):
                z = np.zeros(len(seed)); A, B = z.copy(), z.copy(); A[on], B[on] = a[on], b[on]; x, y = (np.bincount(i, v)[W].sum(1) for v in (A, B)); lo, hi = np.percentile(x[y > 0] / y[y > 0], (2.5, 97.5)); return f"{A.sum() / B.sum():.0%} ({lo:.0%} to {hi:.0%})"
            print(f"\n{title}: {len(own)} steps, {wall.mean():.0%} at a wall; turn over 5 degrees in {(turn > 5).mean():.0%}, at a wall as well {((turn > 5) & wall).mean():.0%}; redrawn true picture differs from the real one by {d['check']:.4f} of an average step")
            for name, on in (("all", turn > -1), ("at a wall", wall), ("not at a wall", ~wall), ("wall, turn 5 to 15", wall & (turn > 5) & (turn <= 15)), ("wall, turn over 15", wall & (turn > 15)), ("not at a wall, turn 5 to 15", ~wall & (turn > 5) & (turn <= 15)), ("not at a wall, turn over 15", ~wall & (turn > 15))):
                if on.sum() < 20: print(f"  {name}: only {on.sum()} steps"); continue
                per = {k: c[k][on].sum() / off[k][on].sum() * 1000 for k in off}
                print(f"  {name} ({on.sum()}): per 1000 px2 turn {per['no turn']:.1f}, shift {per['no shift']:.1f} | cost of forgetting the turn {c['no turn'][on].mean():.2f}, shift {c['no shift'][on].mean():.2f}, dot {c['no dot'][on].mean():.2f}, everything {c['nothing'][on].mean():.2f}; own error {own[on].mean():.2f}")
            bad = wall & (turn > 5); print(f"  whole score: forgetting every turn over 5 degrees at walls costs {ratio(c['no turn'] * bad, own)} of all own error; every turn anywhere {ratio(c['no turn'], own)}")
        sys.exit()
    m = U.model(); e = U.T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; e.reset(seed=0); L = where.shape(e).cpu(); g = np.array(e.block.center_of_gravity); real, again, P0, P1, wall, seed, own = [], {k: [] for k in ("true", *KINDS)}, [], [], [], [], []
    def add(p0, p1):
        for k in again:
            again[k].append(draw(e, forget(k, p0, p1, g)))
        P0.append(p0); P1.append(p1)
    if sys.argv[1] == "push":
        from see import pushes
        W, _, _, _, _, wall, seed, _ = pushes(); last = None
        for x, s in zip(W, seed):
            if s != last: e.reset(seed=int(s)); last = s
            add(x[2][:5], x[3][:5]); real.append(x[4].cuda()); own.append(guess(m, x[0], x[1]))
        real = torch.stack(real).float()
    else:
        import zarr
        r = zarr.open(str(U.HOME / "demos/pusht/pusht/pusht_cchi_v7_replay.zarr"), mode="r"); S, A = np.asarray(r["data/state"]), np.asarray(r["data/action"]); b = 0
        for ep, end in enumerate(np.asarray(r["meta/episode_ends"])):
            for t0 in range(b, end - 26, 50):
                e.reset(seed=0, options={"state": np.r_[S[t0], 0, 0]}); P = [e._get_obs()[:5]]
                def act(t):
                    if t and t % 5 == 0: P.append(e._get_obs()[:5])
                    return (A[t0 + t] - np.array(e.agent.position)) / 100
                pics, acts, gap = U.play(e, act, 25); P.append(e._get_obs()[:5]); z = see(m, pics); a = torch.from_numpy(U.T.moves(acts)).float()
                for k in range(5):
                    if gap[k] < -5: continue      # shoved through a wall, a game glitch
                    add(P[k], P[k+1]); real.append(z[k+1]); own.append(guess(m, z[max(0, k-2):k+1], a[max(0, k-2):k+1])); wall.append(gap[k] < 1.5); seed.append(ep)
            b = end
        real = torch.stack(real); wall, seed = np.array(wall), np.array(seed)
    Z = {k: see(m, v) for k, v in again.items()}; dist = lambda x, y: (x - y).pow(2).sum(-1).cpu().numpy(); cost = {k: dist(Z[k], Z["true"]) for k in KINDS}; check = float(dist(Z["true"], real).mean() / cost["nothing"].mean()); assert check < .01, f"redrawn pictures are not the real ones: {check}"
    torch.save(dict(cost=cost, own=dist(torch.stack(own), real), p0=np.array(P0), p1=np.array(P1), wall=np.asarray(wall), seed=np.asarray(seed), L=L, centre=g, check=check), sys.argv[2]); print(sys.argv[1], len(P0), "steps saved")
