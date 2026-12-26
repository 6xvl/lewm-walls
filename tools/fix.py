"""Does fixing both reasons for the bad wall guesses win more goals?  dose.py: too few wall turns, and taught codes instead of movement.
Every version starts from the original weights and trains only the guessing part, same rounds and batch, on the practice scenes of topup.py:
  neither   wall turns are 0.4% of the steps drawn, taught the next code
  plain     steps drawn evenly (12.7% wall turns), taught the next code: ordinary extra practice, what has won most so far
  both      wall turns are 30% of the steps, taught the next code and, on top, that where.py reads the same block place and angle in the guess as in the
            real next picture (teach.py, "both"): the planner needs codes, so movement can only be added, not replace them
  curious   taught as "both", but nobody tells it what a wall is: steps are drawn by its own surprise (chance ~ its present error to the power 0.7, looked
            up again every 250 rounds). Known idea: prioritized replay, Curious Replay (arXiv 2306.15934). Noted: how many wall turns it picks by itself
Then each plays the goals of lost.py as shipped (blind, two plans of 25 moves, 300 x 30 search), goals through a wall left out, same search draws for all.
Also noted: share and mean error of the real wall turn on the pushes of pressed.py, and the error on human play (what it forgot).
Rule fixed before the first full run: fixing both wins more goals if both minus neither has a 95% range (drawing goals and training runs) above zero;
it is worth using only if both minus plain has too. curious is judged the same way, as a side question.  Three training runs per version only roughly show the luck of training.
  python fix.py run OUT.pt WAY:SEED...  [--rounds N --goals N]       python fix.py show OUT.pt..."""
import argparse, shutil
import numpy as np, torch
import look, see, teach, topup as U, where
from blame import gap
from brain import edge
from dose import drawer
WAYS = {"neither": (.004, False), "plain": (None, False), "both": (.3, True), "curious": ("surprise", True)}

def train(way, seed, rounds, z, a, nxt, rare, held, rd):
    share, move = WAYS[way]; torch.manual_seed(seed); m = U.model(); [p.requires_grad_(True) for p in teach.guessing(m)]; P = teach.guessing(m)
    o = torch.optim.AdamW(P, 2e-4, weight_decay=1e-3); lr = torch.optim.lr_scheduler.OneCycleLR(o, 2e-4, rounds, pct_start=.05); groups = [(h, i[~held[i]]) for h, i in teach.split(z, a)]; odds = torch.tensor([float(len(i)) for _, i in groups])
    def lesson(p, y): x = (p.float() - y).pow(2).mean(1); return x + teach.WEIGHT * (teach.block(rd(p.float())) - teach.block(rd(y))).pow(2).sum(1) / 3 if move else x
    @torch.no_grad()
    def surprise():
        """For every group a drawer that prefers the steps it guesses worst now, and the share of wall turns that gives."""
        m.eval(); c = [torch.cat([lesson(teach.forward(m, z[j, 3-h:], a[j, 3-h:], None), nxt[j]) for j in i.split(4096)]).pow(.7) for h, i in groups]; m.predictor.train()
        return [(lambda x=x: torch.multinomial(x, teach.BATCH, True)) for x in c], sum(o * (x * rare[i]).sum() / x.sum() for o, x, (_, i) in zip(odds, c, groups)).item() / odds.sum().item()
    picked = []; draws = None if share == "surprise" else [(lambda i=i: torch.randint(len(i), (teach.BATCH,), device="cuda")) if share is None else drawer(rare[i], share, teach.BATCH) for _, i in groups]; m.predictor.train()
    for r in range(rounds):
        if share == "surprise" and r % 250 == 0: draws, x = surprise(); picked.append(x)
        k = torch.multinomial(odds, 1).item(); h, i = groups[k]; j = i[draws[k]()]
        with torch.autocast("cuda", torch.bfloat16): p = teach.forward(m, z[j, 3-h:], a[j, 3-h:], None)
        loss = lesson(p, nxt[j]).mean()
        o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); o.step(); lr.step()
    return m.eval().requires_grad_(False), picked

if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("cmd"); q.add_argument("files", nargs="+"); q.add_argument("--rounds", type=int, default=5000); q.add_argument("--goals", type=int); q = q.parse_args()
    if q.cmd == "run":
        out, *jobs = q.files; rd = where.reader(); W, zt, at, p0, p1, wall, _, L = see.pushes(); z, a, q0, q1, held = see.practice(); T = see.moved(p0, p1)[:, 2].cpu(); on = torch.tensor(wall) & (T.abs() > .5)
        nxt = torch.cat([d["z"][d["gap"][:, t] > -5, t+1] for f in see.FILES for d in [torch.load(f)] for t in range(d["a"].shape[1])]).float().cuda(); assert len(nxt) == len(z); rare = (edge(q1, L) < 5) & (see.moved(q0, q1)[:, 2].abs() > .5)
        l = L.cpu().numpy(); rows = [r for r in torch.load(look.D / "lost_original.pt", weights_only=False)["rows"] if min(gap(r["start"], l), gap(r["goal"], l)) >= -5][:q.goals]; E = [U.T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped for _ in range(min(50, len(rows)))]; res = []; demo = U.check(True)
        for job in jobs:
            way, seed = job.split(":"); m, picked = train(way, int(seed), q.rounds, z, a, nxt, rare, held, rd); g = teach.read(rd, p0, teach.guess(m, zt, at))[:, 2]
            won = np.concatenate([look.play(m, E[:len(rows[i:i+50])], rows[i:i+50], "blind", 1 + i // 50) for i in range(0, len(rows), 50)])
            res.append(dict(picked=picked, way=way, seed=int(seed), won=won, goals=[r["seed"] for r in rows], gap=np.array([min(gap(r["start"], l), gap(r["goal"], l)) for r in rows]), share=float((g * T)[on].sum() / (T ** 2)[on].sum()), miss=float((g - T)[on].abs().mean() * 10), human=float(U.error(m, *demo))))
            print(job, "won", int((won > 0).sum()), "of", len(won), {k: round(res[-1][k], 3) for k in ("share", "miss", "human")}, flush=True); torch.save(res, out)
            if q.goals is None: d = U.OUT / f"fix_{way}_{seed}/hf_pusht"; d.mkdir(parents=True, exist_ok=True); shutil.copy(U.HOME / "hf_pusht/config.json", d); torch.save(m.state_dict(), d / "weights.pt")
    else:
        R = sorted((r for f in q.files for r in torch.load(f, weights_only=False)), key=lambda r: r["seed"]); assert all(r["goals"] == R[0]["goals"] for r in R); assert len({(r["way"], r["seed"]) for r in R}) == len(R); G = R[0]["gap"]; rng = np.random.default_rng(0)
        w = {k: np.array([r["won"] > 0 for r in R if r["way"] == k], float) for k in WAYS}; print(f"{len(G)} goals, {(G < 5).sum()} touching a wall; one number per training run")
        for k in WAYS: x = [r for r in R if r["way"] == k]; print(f"  {k:8s}won {w[k].sum(1).astype(int).tolist()}, at walls {w[k][:, G < 5].sum(1).astype(int).tolist()}; wall turn share " + ", ".join(f"{r['share']:.0%}" for r in x) + "; error " + ", ".join(f"{r['miss']:.1f}" for r in x) + " degrees; human play " + ", ".join(f"{r['human']:.3f}" for r in x) + " (original 0.046)" + (f"; wall turns it picked, first to last: " + ", ".join(f"{r['picked'][0]:.0%} to {r['picked'][-1]:.0%}" for r in x) if k == "curious" else ""))
        def lead(a, b, on):
            x, y = w[a][:, on], w[b][:, on]; n = x.shape[1]; d = []
            for _ in range(10000): c = rng.integers(0, n, n); d.append(x[rng.integers(0, len(x), len(x))][:, c].mean() - y[rng.integers(0, len(y), len(y))][:, c].mean())
            lo, hi = np.percentile(d, (2.5, 97.5)); return (x.mean() - y.mean()) * 100, lo * 100, hi * 100
        for a, b in (("both", "neither"), ("both", "plain"), ("plain", "neither"), ("curious", "neither"), ("curious", "plain"), ("curious", "both")):
            for n, on in (("all goals", G > -99), ("walls", G < 5)): d, lo, hi = lead(a, b, on); print(f"  {a} minus {b}, {n}: {d:+.1f} points ({lo:+.1f} to {hi:+.1f})" + (("  rule: " + ("yes" if lo > 0 else "not shown")) if n == "all goals" and b != "both" and a != "plain" else ""))
