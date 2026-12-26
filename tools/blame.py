"""Why are goals lost at walls: the guessing, the scoring of plans, or the search?  Swap in a perfect part, one at a time, and search again.  No training.
Every way plans the first 25 moves from the same start with the same search (100 plans, 10 rounds, best 10 kept, same random draws) and plays its plan for real:
  original, practised   the model guesses how a plan ends, the plan is scored by the distance between codes (as shipped, but a smaller search)
  real end              the real game says how the plan ends, its real picture is scored by the distance between codes: perfect guessing
  real end + place      the real game, scored by the game's own winning rule on the true positions: perfect guessing and scoring
What is lost between the ways: guessing = real end minus model, scoring = place minus real end, the rest = search.
All goals can be reached: the player that made them did it in 25 moves. Search here also covers that the planner plays the average of its best plans, which
can miss although single ones won, and the budget is a ninth of the shipped one: before blaming search, repeat with the full budget. Scoring also covers
that only the end is judged while a win counts at any move. The real game may win by pushing the block through a wall on the way.
The parts are taken away in this order; another order could share the losses differently. Real end needs the game itself, so it is a measuring tool, not a fix.
Goals: of the 150 of lost.py, those with the block within 5 px of a wall at start or goal ("wall") and those 30 px or more clear of it ("open"), by the
block's edge; goals or starts more than 5 px through a wall (game glitch) are left out.
Rule fixed before the first full run: the main cause at walls is the largest of guessing, scoring and rest for the practised model, if it beats each of
the other two with a 95% range (drawing goals) above zero; otherwise: shared.  Added before any result was seen: wall minus open for each part, since a
loss that is as large in the open is not what walls add.
  python blame.py play SHARD OF OUT.pt [GOALS]       python blame.py show OUT.pt..."""
import sys
import numpy as np, torch
import topup as U, where
from cost import see
from lost import imagine, off
T = U.T; D = T.Path("data"); MODELS = {"original": D / "hf_pusht", "practised": D / "topup/teach_code/hf_pusht"}; WAYS = (*MODELS, "real end", "real end + place")
PLANS, ROUNDS, BEST = 100, 10, 10

def gap(s, L):
    """Smallest distance in px from the block's edge to a wall, negative = through it."""
    c, n = np.cos(s[4]), np.sin(s[4]); v = L @ np.array([[c, n], [-n, c]]) + s[2:4]; return min((v.min(0) - 7).min(), (504 - v.max(0)).min())

def really(e, r, plans, draw):
    """Plays plans (n x 25 x 2) for real: final positions, final pictures, won at any move."""
    end, pics, won = [], [], []
    for p in plans:
        e.reset(seed=int(r["seed"]), options={"state": r["start"]}); e._set_goal_state(r["goal"]); ok = False
        for a in p: ok |= bool(e.step(a)[2])
        end.append(e._get_obs()); won.append(ok)
        if draw: pics.append(T.pic(e))
    return np.array(end), pics, np.array(won)

def search(score, seed):
    rng = np.random.default_rng(seed); mean, std = np.zeros((5, 10)), np.ones((5, 10))
    for _ in range(ROUNDS):
        x = mean + std * rng.standard_normal((PLANS, 5, 10)); x[0] = mean; best = x[np.argsort(score(x.reshape(PLANS, 25, 2) * T.STD + T.MEAN))[:BEST]]; mean, std = best.mean(0), best.std(0, ddof=1)
    return mean.reshape(25, 2) * T.STD + T.MEAN

if __name__ == "__main__":
    if sys.argv[1] == "play":
        k, of = int(sys.argv[2]), int(sys.argv[3]); M = {n: U.model(h) for n, h in MODELS.items()}; e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; e.reset(seed=0); L = where.shape(e).cpu().numpy(); out = []
        eyes = lambda m: [v for n, v in m.state_dict().items() if n.startswith(("encoder.", "projector."))]; assert all(torch.equal(a, b) for a, b in zip(*map(eyes, M.values()))), "these models see differently"
        G = [(r, g) for r in torch.load(D / "out/lost_original.pt", weights_only=False)["rows"] for g in [min(gap(r["start"], L), gap(r["goal"], L))] if -5 <= g < 5 or g >= 30][k::of]
        for r, g in G[:int(sys.argv[5]) if len(sys.argv) > 5 else None]:
            first = r["plans"][0][0]; goal = see(M["original"], [r["goal_pic"]])[0]; near = lambda z: (z - goal).pow(2).sum(-1).cpu().numpy()
            def rule(p): far, turn = off(r["goal"], really(e, r, p, False)[0]); return np.maximum(far, turn)
            score = {n: lambda p, m=m: near(imagine(m, first, p)[:, -1]) for n, m in M.items()} | {"real end": lambda p: near(see(M["original"], really(e, r, p, True)[1])), "real end + place": rule}
            plans = np.stack([search(score[w], r["seed"]) for w in WAYS]); end, pics, won = really(e, r, plans, True)
            out.append(dict(seed=r["seed"], gap=g, plans=plans, end=end, won=won, off=np.stack(off(r["goal"], end), 1), real=near(see(M["original"], pics)), believed=np.stack([score[n](plans) for n in M])))
        torch.save(out, sys.argv[4]); print("done", len(out), flush=True)
    else:
        R = [r for f in sys.argv[2:] for r in torch.load(f, weights_only=False)]; assert len({r["seed"] for r in R}) == len(R); rng = np.random.default_rng(0); g = np.array([r["gap"] for r in R]); W = np.array([r["won"] for r in R], float); last = np.array([(r["off"].max(1) < 20) for r in R], float)
        draw = lambda d: d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        def line(n, d, o=None): q = np.percentile(draw(d) - (0 if o is None else draw(o)), (2.5, 97.5)); print(f"    {n:34s}{(d.mean() - (0 if o is None else o.mean()))*100:+5.0f} points ({q[0]*100:+.0f} to {q[1]*100:+.0f})"); return q[0]
        parts = lambda w, i: {"guessing": w[:, 2] - w[:, i], "scoring": w[:, 3] - w[:, 2], "rest": 1 - w[:, 3]}
        for name, m in (("wall", g < 5), ("open", g >= 30)):
            w = W[m]; print(f"{name}: {m.sum()} goals, won at any of the 25 moves / still won after the last one"); [print(f"  {n:20s}{w[:, i].mean()*100:4.0f}% / {last[m][:, i].mean()*100:.0f}%") for i, n in enumerate(WAYS)]
            for i, n in enumerate(MODELS):
                lost = parts(w, i); print(f"  {n} loses by"); [line(*x) for x in lost.items()]; top = max(lost, key=lambda x: lost[x].mean())
                if n == "practised": print("  rule:", top if all([line(f"{top} minus {o}", lost[top] - lost[o]) > 0 for o in lost if o != top]) else "shared")
            for i, n in enumerate(MODELS):
                s = np.array([r["won"][2] and not r["won"][i] for r in R], bool) & m; b, c = np.array([r["believed"][i] for r in R]), np.array([r["real"] for r in R]); likes, truly = b[s, 2] < b[s, i], c[s, 2] < c[s, i]
                print(f"  {n}: lost, but won with the real end: {s.sum()}. That winning plan against its own: prefers its own though the real codes prefer the winner (guessed wrong) {(~likes & truly).sum()}; prefers the winner too (did not find it) {likes.sum()}; the real codes also prefer its own (scoring) {(~likes & ~truly).sum()}")
        for i, n in enumerate(MODELS):
            a, b = parts(W[g < 5], i), parts(W[g >= 30], i); print(f"{n}, wall minus open"); [line(k, a[k], b[k]) for k in a]
