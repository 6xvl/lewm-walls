"""Where does a lost goal go wrong: the turn, the place, the imagining, the scoring of plans or the search?  Same 150 goals as try_lewm.py.
The game counts a goal as won when dot and block together are less than 20 px off (one distance over both) and the block less than 20 degrees.
  python lost.py play HOME OUT.pt        plays the goals again exactly as try_lewm.py did (must win the same ones) and records every plan: what the model
                                         imagined, read by where.py, and what really happened. A plan is always finished, also after a win.
  python lost.py pool OUT.pt PLAY.pt...  for the first 25 moves only: takes the first plan of every version and 10 shaken copies of each, plays all of them
                                         for real and asks who would pick a winning one: each model by its imagined code (as in play), somebody who knows
                                         the real final picture's code (perfect imagining, same scoring), somebody who knows the real final positions
                                         (perfect scoring too), anybody (is there a winner in the pool at all). The pool is small and made around the
                                         models' own plans, so this compares pickers and says nothing about all possible plans.
                                         The pickers judge the position after the 25th move, play counts a win at any moment, so both are shown.
Place and turn are not fully apart: the point the game measures the block by is not its centre, so a turn also moves it.
  python lost.py show POOL.pt PLAY.pt..."""
import contextlib, io, json, sys, types
import numpy as np, torch
import topup as U, where
from cost import see
T = U.T; LISTS = ((700000, 100, "new_matched_700000", "goals_700000"), (1000, 50, "matched", "goals_1000"))
def off(goal, s):
    """Distance of dot and block together (px) and of the angle (degrees) from the goal; the winning rule is both under 20."""
    a = np.abs(goal[4] - s[..., 4]) % (2 * np.pi); return np.linalg.norm(goal[:4] - s[..., :4], axis=-1), np.degrees(np.minimum(a, 2 * np.pi - a))
@torch.inference_mode()
def imagine(m, first, plans):
    """Codes after 5, 10 .. 25 moves for plans (n x 25 x 2) from one picture."""
    a = torch.from_numpy(T.moves(plans)).float()[None].cuda(); x = T.ready([first])[None, None].cuda().expand(1, len(plans), -1, -1, -1, -1); return m.rollout({"pixels": x, "action": a[:, :, :1]}, a)["predicted_emb"][0, :, 1:].float()
def places(rd, z, L=None): y = rd(z); return torch.cat([y[..., :4] * 128 + 256, torch.atan2(y[..., 5], y[..., 4])[..., None]], -1).cpu().numpy()

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "play":
        home = T.Path(sys.argv[2]); m = U.model(home / "hf_pusht"); e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; rd = where.reader(); rows = []
        for first, n, old, new in LISTS:
            solver = T.CEMSolver(m, batch_size=1, num_samples=300, n_steps=30, topk=30, device="cuda", seed=42); solver.configure(action_space=T.gym.spaces.Box(-1, 1, (1, 2)), n_envs=1, config=types.SimpleNamespace(horizon=5, action_block=5))
            f = home / f"out/{new}.json"; past = json.load(open(f if f.exists() else home / f"out/{old}.json"))["results"]; assert len(past) == n
            for r in past:
                T.SPEED = .5; s = T.situation(e, r["seed"]); goal = s["goal"]; e.reset(seed=s["seed"], options={"state": s["s"]}); e._set_goal_state(goal); S, plans, won = [e._get_obs()], [], None
                for _ in range(2):
                    now = T.pic(e)
                    with contextlib.redirect_stdout(io.StringIO()): o = solver.solve({"pixels": T.ready([now])[None], "goal": T.ready([s["frames"][-1]])[None], "action": torch.zeros(1, 1, 10)})
                    acts = o["actions"][0].reshape(25, 2).numpy() * T.STD + T.MEAN; plans.append((now, acts, places(rd, imagine(m, now, acts[None])[0])))
                    for a in acts:
                        ok = e.step(a)[2]; S.append(e._get_obs())
                        if ok and won is None: won = len(S) - 1
                    if won is not None: break
                assert (won is not None) == r["model"], f"goal {r['seed']} went differently this time"
                rows.append(dict(seed=r["seed"], start=s["s"], goal=goal, goal_pic=s["frames"][-1], S=np.array(S), plans=plans, won=won))
            print(sys.argv[3], first, "won", sum(x["won"] is not None for x in rows), flush=True)
        torch.save(dict(home=str(home), rows=rows), sys.argv[3])
    elif cmd == "pool":
        P = [torch.load(f, weights_only=False) for f in sys.argv[3:]]; M = [U.model(T.Path(p["home"]) / "hf_pusht") for p in P]; e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; rng = np.random.default_rng(0); out = []; rd = where.reader()
        for g in zip(*(p["rows"] for p in P)):
            r = g[0]; assert all(x["seed"] == r["seed"] for x in g); base = np.stack([x["plans"][0][1] for x in g]); shake = np.repeat(rng.normal(0, 1, (len(g), 10, 5, 2)), 5, 2) * np.array([.05] * 5 + [.1] * 5)[None, :, None, None]
            plans = np.concatenate([base, (base[:, None] + shake).reshape(-1, 25, 2)]); wins, end, pics = [], [], []
            for a in plans:
                e.reset(seed=int(r["seed"]), options={"state": r["start"]}); e._set_goal_state(r["goal"]); ok = False
                for x in a: ok |= bool(e.step(x)[2])
                wins.append(ok); end.append(e._get_obs()); pics.append(T.pic(e))
            z = see(M[0], pics + [r["goal_pic"]]); cost = lambda c: (c - z[-1]).pow(2).sum(-1).cpu().numpy(); far, turn = off(r["goal"], np.array(end)); read = places(rd, z[:-1])
            out.append(dict(seed=r["seed"], end=np.array(end), read=read, wins=np.array(wins), true_code=cost(z[:-1]), true_place=np.maximum(far, turn), believed=np.stack([cost(imagine(m, r["plans"][0][0], plans)[:, -1]) for m in M])))
        torch.save(dict(names=[T.Path(p["home"]).name for p in P], rows=out), sys.argv[2]); print(len(out), "goals,", len(plans), "plans each")
    else:
        Q = torch.load(sys.argv[2], weights_only=False); P = [torch.load(f, weights_only=False) for f in sys.argv[3:]]; rng = np.random.default_rng(0); pct = lambda x: f"{np.sum(x):3.0f} ({100*np.mean(x):.0f}%)"
        for p in P:
            R = p["rows"]; lost = [r for r in R if r["won"] is None]; near = []
            for r in lost: f, t = off(r["goal"], r["S"][1:]); k = np.maximum(f, t).argmin(); near.append((f[k], t[k], np.linalg.norm(r["goal"][:2] - r["S"][1+k, :2]), np.linalg.norm(r["goal"][2:4] - r["S"][1+k, 2:4]), (f < 20).any(), (t < 20).any()))
            near = np.array(near); f, t = near[:, 0] >= 20, near[:, 1] >= 20; every = [off(r["goal"], r["S"][1:]) for r in R]
            print(f"\n{T.Path(p['home']).name}: won {len(R) - len(lost)} of {len(R)}; at the closest moment of the {len(lost)} lost ones: only the place wrong {pct(f & ~t)}, only the turn wrong {pct(t & ~f)}, both {pct(f & t)}; middle values: place {np.median(near[:, 0]):.0f} px (dot {np.median(near[:, 2]):.0f}, block {np.median(near[:, 3]):.0f}), turn {np.median(near[:, 1]):.0f} degrees")
            block = [((np.linalg.norm(r["goal"][2:4] - r["S"][1:, 2:4], axis=1) < 20) & (x[1] < 20)).any() for r, x in zip(R, every)]
            print(f"  would win if the turn didn't count {sum((x[0] < 20).any() for x in every)}, if the dot didn't count {sum(block)}, if the place didn't count {sum((x[1] < 20).any() for x in every)}")
            E = []
            for r in R: im, real = r["plans"][0][2], r["S"][[5, 10, 15, 20, 25]]; d = np.abs((im[:, 4] - real[:, 4] + np.pi) % (2 * np.pi) - np.pi); E.append(np.stack([np.linalg.norm(im[:, :2] - real[:, :2], axis=1), np.linalg.norm(im[:, 2:4] - real[:, 2:4], axis=1), np.degrees(d)]))
            E = np.array(E); mid = np.median(E, 0); print("  first plan, imagined against real, middle error after 5, 10, 15, 20, 25 moves: " + "; ".join(f"{n} " + " ".join(f"{v:.0f}" for v in mid[i]) for i, n in enumerate(("dot px", "block px", "turn deg")))); b = [off(r["goal"], r["plans"][0][2][-1][None]) for r in R]; b = np.array([(x[0][0] < 20) and (x[1][0] < 20) for x in b]); w = np.array([r["won"] is not None and r["won"] <= 25 for r in R]); print(f"  first plan: imagined to end in a win {b.sum()}, of those really won within it {(b & w).sum()}; won within it at all {w.sum()}")
        R = Q["rows"]; print(f"\nPOOL: {len(R)} goals, {len(R[0]['wins'])} plans each; picked plan wins at any of its 25 moves / still wins after the last one"); W = {f"{n}, by its imagined code": np.array([r["wins"][r["believed"][i].argmin()] for r in R]) for i, n in enumerate(Q["names"])}
        pick = {f"{n}, by its imagined code": [r["believed"][i].argmin() for r in R] for i, n in enumerate(Q["names"])} | {"knows the real final code": [r["true_code"].argmin() for r in R], "knows the real final positions": [r["true_place"].argmin() for r in R]}
        W |= {"knows the real final code": np.array([r["wins"][r["true_code"].argmin()] for r in R]), "knows the real final positions": np.array([r["wins"][r["true_place"].argmin()] for r in R]), "a winner exists": np.array([r["wins"].any() for r in R]), "picked blindly": np.array([r["wins"].mean() for r in R])}
        for k, x in W.items(): last = sum(r["true_place"][j] < 20 for r, j in zip(R, pick[k])) if k in pick else sum((r["true_place"] < 20).any() if "exists" in k else (r["true_place"] < 20).mean() for r in R); print(f"  {k:36s}{x.sum():6.0f} /{last:4.0f}")
        c, x = W["knows the real final code"].astype(float), W["knows the real final positions"].astype(float)
        for n, a, b in [(f"real code minus {k.split(',')[0]}", c, W[k]) for k in list(W)[:len(Q["names"])]] + [("real positions minus real code", x, c)]: d = a - b; q = d[rng.integers(0, len(d), (4000, len(d)))].mean(1) * 100; print(f"  {n}: {d.mean()*100:+.0f} points (95% {np.percentile(q, 2.5):+.0f} to {np.percentile(q, 97.5):+.0f})")
        rank = lambda x: x.argsort().argsort(); C = np.array([[[np.corrcoef(rank(r["believed"][i]), rank(r[t]))[0, 1] for t in ("true_code", "true_place")] for i in range(len(Q["names"]))] + [[1, np.corrcoef(rank(r["true_code"]), rank(r["true_place"]))[0, 1]]] for r in R])
        print("  how well each orders the plans of a goal (1 = perfectly, average over goals), by real final code / by real final positions"); [print(f"    {n:34s}{C[:, i, 0].mean():.2f} / {C[:, i, 1].mean():.2f}") for i, n in enumerate((*Q["names"], "the real code itself"))]
        for a, b in ((1, 0), (2, 0), (2, 1)):
            if len(Q["names"]) > a: d = (C[:, a] - C[:, b]); q = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), (2.5, 97.5), 0); print(f"    {Q['names'][a]} minus {Q['names'][b]}: {d[:, 0].mean():+.2f} ({q[0, 0]:+.2f} to {q[1, 0]:+.2f}) / {d[:, 1].mean():+.2f} ({q[0, 1]:+.2f} to {q[1, 1]:+.2f})")
        d = np.concatenate([np.stack([np.linalg.norm(r["read"][:, :2] - r["end"][:, :2], axis=1), np.linalg.norm(r["read"][:, 2:4] - r["end"][:, 2:4], axis=1), np.degrees(np.abs((r["read"][:, 4] - r["end"][:, 4] + np.pi) % (2 * np.pi) - np.pi))], 1) for r in R]); print("  the reader's own middle error on the real final pictures: dot {:.0f} px, block {:.0f} px, turn {:.0f} degrees".format(*np.median(d, 0)))
