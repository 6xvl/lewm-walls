"""Why does the practised model guess badly at walls, and does it know that there is a wall?  No training.  Goals as in blame.py ("wall" / "open").
Error = mean distance in px between the block's corners as guessed (read from the code by where.py) and as they really end; 'reader' = the same from the
real picture, the floor.  Three sets of 25 moves per goal: those of the player that made the goal, the plan the model picked, the plan picked with the
real game (both from blame.py).
  touchy   the same moves for real from blurred starts: how far the real ends spread, for 25 moves and for one push. "reader blur" = as much as where.py
           misses on real pictures (middle error dot 9 px, block 6 px, turn 4 degrees), "third" = a third of it. How sharp the eyes really are is not
           known, the reader only gives an upper bound: where the spread in the open is larger than the model's own error there, the blur is too strong.
           A spread as large as the model's error means that the start may simply not be known well enough.
  plans    the error on the player's moves against the planner's: is it only the planner's odd moves?
  pushes   the error of one push of 5 moves from real pictures, against 25 moves imagined from one picture: wrong at once or piling up?
  twin     does it know the wall: one push at the wall, and the same push with dot and block moved together 80 px or more off the wall. The wall effect is how
           the block's movement differs between the two. Printed: the share of the real wall effect in the guess (slope through zero, 100% = all of it),
           for place and turn; pushes where the wall really changes the block's movement by 3 px or 3 degrees. 'eyes' = the same from real pictures.
Ranges: 95%, drawing whole goals.
  python why_guess.py play SHARD OF OUT.pt [GOALS]      python why_guess.py show OUT.pt..."""
import sys
import numpy as np, torch
import topup as U, where
from cost import see
from lost import imagine, places
from blame import gap, D, MODELS
T = U.T; SETS = ("player's moves", "model's plan", "real-game plan"); BLUR = np.array([9 / 1.177, 9 / 1.177, 6 / 1.177, 6 / 1.177, np.radians(4) / .6745])      # spreads whose middle error is 9 px, 6 px, 4 degrees

def corners(s, L):
    c, n = np.cos(s[..., 4]), np.sin(s[..., 4]); return L @ np.stack([np.stack([c, n], -1), np.stack([-n, c], -1)], -2) + s[..., None, 2:4]
def far(a, b, L): return np.linalg.norm(corners(a, L) - corners(b, L), axis=-1).mean(-1)
def turned(a, b): return (b - a + np.pi) % (2 * np.pi) - np.pi

def run(e, start, moves, seed=0):
    """Real positions (start and after every 5 moves) and pictures."""
    e.reset(seed=int(seed), options={"state": start}); S, P = [e._get_obs()], [T.pic(e)]
    for i, a in enumerate(moves):
        e.step(a)
        if i % 5 == 4: S.append(e._get_obs()); P.append(T.pic(e))
    return np.array(S)[:, :5], P

@torch.inference_mode()
def one_push(m, z, a):
    """Guess after each push from up to 3 real codes before it."""
    act = torch.from_numpy(T.moves(a[None])).float().cuda(); return torch.stack([m.predict(z[None, max(0, k-2):k+1], m.action_encoder(act[:, max(0, k-2):k+1]))[0, -1] for k in range(len(z) - 1)]).float()

if __name__ == "__main__":
    if sys.argv[1] == "play":
        k, of = int(sys.argv[2]), int(sys.argv[3]); m = U.model(MODELS["practised"]); rd = where.reader(); e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; e.reset(seed=0); L = where.shape(e).cpu().numpy(); out = []
        rows = {r["seed"]: r for r in torch.load(D / "out/lost_original.pt", weights_only=False)["rows"]}; R = [r for i in range(3) for r in torch.load(D / f"out/blame_{i}.pt", weights_only=False)][k::of]
        for r in R[:int(sys.argv[5]) if len(sys.argv) > 5 else None]:
            q = rows[r["seed"]]; T.SPEED = .5; s = T.situation(e, r["seed"]); assert np.allclose(s["goal"], q["goal"]); rng = np.random.default_rng(r["seed"]); rec = dict(seed=r["seed"], gap=r["gap"], sets=[], twin=[])
            for a in (s["acts"], r["plans"][1], r["plans"][2]):
                S, P = run(e, q["start"], a); z = see(m, P); long_, one, eye = places(rd, imagine(m, P[0], a[None])[0]), places(rd, one_push(m, z, a)), places(rd, z[1:])
                spread = [np.mean([far(run(e, np.r_[q["start"][:5] + rng.normal(0, BLUR * b), q["start"][5:]], a)[0][1:], S[1:], L) for _ in range(6)], 0) for b in (1/3, 1)]; still = lambda j: run(e, np.r_[S[j], 0, 0], a[j*5:j*5+5])[0][1]
                shake = [[np.mean([far(run(e, np.r_[S[j] + rng.normal(0, BLUR * b), 0, 0], a[j*5:j*5+5])[0][1], still(j), L) for _ in range(6)]) for j in range(5)] for b in (1/3, 1)]
                rec["sets"].append(dict(long=far(long_, S[1:], L), one=far(one, S[1:], L), eye=far(eye, S[1:], L), spread=np.array(spread), shake0=np.array(shake[0]), shake1=np.array(shake[1]), moved=far(S[1:], S[:-1], L), wall=np.array([gap(x, L) for x in S])))
                for j in range(5):
                    if not (-5 <= min(gap(S[j], L), gap(S[j+1], L)) < 5 and far(S[j+1], S[j], L) >= 3): continue
                    c = corners(S[j], L); lo, hi = c.min(0) - 7, 504 - c.max(0); d = np.where(lo < 80, 80 - lo, np.where(hi < 80, hi - 80, 0)); moved = S[j].copy(); moved[:4] += np.tile(d, 2)
                    if not (30 < moved[:2]).all() or not (moved[:2] < 480).all(): continue
                    push = a[j*5:j*5+5]; pair = [run(e, np.r_[x, 0, 0], push) for x in (S[j], moved)]; t = []
                    if gap(pair[1][0][1], L) < 10 or gap(pair[0][0][1], L) < -5: continue
                    for st, pc in pair:
                        zz = see(m, pc); b0, g, y = places(rd, zz[:1])[0], places(rd, one_push(m, zz, push))[0], places(rd, zz[1:])[0]
                        t.append([np.r_[x[2:4] - o[2:4], turned(o[4], x[4])] for o, x in ((st[0], st[1]), (b0, g), (b0, y))])
                    rec["twin"].append(np.array(t[0]) - np.array(t[1]))
            out.append(rec)
        torch.save(out, sys.argv[4]); print("done", len(out), flush=True)
    else:
        R = [r for f in sys.argv[2:] for r in torch.load(f, weights_only=False)]; assert len({r["seed"] for r in R}) == len(R); rng = np.random.default_rng(0)
        def mid(v): q = np.percentile(np.median(v[rng.integers(0, len(v), (4000, len(v)))], 1), (2.5, 97.5)); return f"{np.median(v):4.0f} ({q[0]:.0f}-{q[1]:.0f})"
        for name, Q in (("wall", [r for r in R if r["gap"] < 5]), ("open", [r for r in R if r["gap"] >= 30])):
            print(f"{name}: {len(Q)} goals, middle error in px\n  {'':16s}25 moves imagined | reader | real spread, third | reader blur || one push: guess | reader | block really moved | real spread, third | reader blur")
            for i, n in enumerate(SETS):
                g = [r["sets"][i] for r in Q]; ok = [x["moved"] >= 3 for x in g]; one = lambda k: np.array([x[k][o].mean() for x, o in zip(g, ok) if o.any()]); print(f"  {n:16s}" + " | ".join(mid(np.array(v)) for v in ([x["long"][4] for x in g], [x["eye"][4] for x in g], [x["spread"][0, 4] for x in g], [x["spread"][1, 4] for x in g])) + " || " + " | ".join(mid(one(k)) for k in ("one", "eye", "moved", "shake0", "shake1")))
        T_ = [np.array(r["twin"]) for r in R if len(r["twin"])]
        for n, ix, lim in (("place", slice(0, 2), 3), ("turn", slice(2, 3), np.radians(3))):
            X = [t[np.linalg.norm(t[:, 0, ix], axis=-1) >= lim] for t in T_]; X = [x for x in X if len(x)]; s = np.array([[[(x[:, j, ix] * x[:, 0, ix]).sum() for j in (1, 2)] + [(x[:, 0, ix] ** 2).sum()]][0] for x in X]); b = s[rng.integers(0, len(s), (10000, len(s)))].sum(1); f = lambda j: "{:.0f}% ({:.0f} to {:.0f})".format(s[:, j].sum() / s[:, 2].sum() * 100, *np.percentile(b[:, j] / b[:, 2] * 100, (2.5, 97.5)))
            print(f"twin, {n}: {sum(map(len, X))} pushes from {len(X)} goals; share of the real wall effect in the guess {f(0)}, in what the eyes see {f(1)}")
