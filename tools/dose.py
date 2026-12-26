"""Why did the model never learn what a wall does: too few wall turns, or being taught codes instead of movement?  Two things changed, one at a time.
  examples   how many of the steps drawn for practice are wall turns (block within 5 px of a wall after the push, turned over 5 degrees):
             0.4% as in the training file of the original (learned.py: 0.39%), or 30%.  Always the same pool of practice steps, only drawn more or less often
  teaching   the next code, as the model is taught (movement then read by where.py), or the true movement of the block
Learners: "net" = small net from scratch on the newest code + push (teach.py), two seeds; "model" = the model's own guessing part from the original weights,
MODEL_ROUNDS rounds, one run; taught movement it has one extra layer in place of its last small net.  Same rounds and batch in every cell of a learner.
Test: share of the real turn (over 5 degrees) in the guess, on the pushes of pressed.py (other scenes), at walls and far.  'true next code' = what the reader
finds in the real next picture: the ceiling for code-taught cells.
Rule fixed before the first full run, for each learner, wall turns: examples = 30% minus 0.4%, average of both teachings; teaching = movement minus codes,
average of both amounts. One is named the main reason if its own 95% range (drawing scenes) and its lead over the other are above zero; both if both help
and neither leads; neither if none is above zero; "only X shown" if one is above zero without a clear lead.  (Own range added after review, before the results were read.)
Limits: this shows what helps learning here, at this short length. The share of 0.4% is that of the original, the number of looks is not: the model sees each
wall turn about once there, the original had many passes, from scratch, with its eyes, on far more and other steps. Movement starts from a new layer and codes
from trained weights, and a blurred guessed code may read worse than a true one, so a lead of movement mixes teaching with reading. The ranges do not hold
the luck of training: two runs per cell for the net, one for the model. The net keeps its best round on held scenes, the model its last.
  python dose.py net|model OUT.pt [ROUNDS]        python dose.py show OUT.pt..."""
import sys
import numpy as np, torch
import see, teach, topup as U, where
from brain import edge
AMOUNTS, TAUGHT, MODEL_ROUNDS = (.004, .3), ("codes", "movement"), 2000

def drawer(rare, share, n):
    """Draws n rows, on average `share` of them from the rows marked rare."""
    a, b = torch.nonzero(rare)[:, 0], torch.nonzero(~rare)[:, 0]; return lambda: torch.where(torch.rand(n, device="cuda") < share, a[torch.randint(len(a), (n,), device="cuda")], b[torch.randint(len(b), (n,), device="cuda")])

def rule(e, g, lead):
    """e, g, lead: (value, draws) of the effect of examples, of teaching, and of the larger over the smaller."""
    up = lambda x: np.percentile(x[1], 2.5) > 0; help_ = [n for n, x in (("examples", e), ("teaching", g)) if up(x)]; name = "examples" if e[0] > g[0] else "teaching"
    return "neither" if not help_ else name if name in help_ and up(lead) else "both" if len(help_) == 2 else f"only {help_[0]} shown, no clear lead"

if __name__ == "__main__":
    if sys.argv[1] in ("net", "model"):
        who = sys.argv[1]; rd = where.reader(); W, zt, at, p0, p1, wall, seed, L = see.pushes(); z, a, q0, q1, held = see.practice(); Y = see.moved(q0, q1); G = {}
        nxt = torch.cat([d["z"][d["gap"][:, t] > -5, t+1] for f in see.FILES for d in [torch.load(f)] for t in range(d["a"].shape[1])]).float().cuda(); assert len(nxt) == len(z); real = torch.stack([x[4] for x in W]).float().cuda()
        rare = (edge(q1, L) < 5) & (Y[:, 2].abs() > .5); print(f"{who}: {len(z)} practice steps, {int(rare.sum())} wall turns ({rare.float().mean():.1%})", flush=True); G["true next code"] = [teach.read(rd, p0, real)]
        if who == "net":
            teach.ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else teach.ROUNDS; X, T = (torch.cat([u[:, -1], v[:, -1]], 1) for u, v in ((z, a), (zt, at)))
            for s in range(2):
                for f in AMOUNTS:
                    for t in TAUGHT:
                        torch.manual_seed(s); g = teach.small(X, Y if t == "movement" else nxt - z[:, -1], held, T, s, drawer(rare[~held], f, teach.BATCH)); G.setdefault((t, f), []).append(g.cpu() if t == "movement" else teach.read(rd, p0, zt[:, -1] + g)); print(who, t, f, s, flush=True)
        else:
            N = int(sys.argv[3]) if len(sys.argv) > 3 else MODEL_ROUNDS
            for f in AMOUNTS:
                for t in TAUGHT:
                    torch.manual_seed(0); m = U.model(); [p.requires_grad_(True) for p in teach.guessing(m)]; head = torch.nn.Linear(192, 3).cuda() if t == "movement" else None; P = teach.guessing(m) + (list(head.parameters()) if head else [])
                    o = torch.optim.AdamW(P, 2e-4, weight_decay=1e-3); lr = torch.optim.lr_scheduler.OneCycleLR(o, 2e-4, N, pct_start=.05); groups = [(h, i[~held[i]]) for h, i in teach.split(z, a)]; odds = torch.tensor([float(len(i)) for _, i in groups]); draws = [drawer(rare[i], f, teach.BATCH) for _, i in groups]; m.predictor.train()
                    for r in range(N):
                        k = torch.multinomial(odds, 1).item(); h, i = groups[k]; j = i[draws[k]()]
                        with torch.autocast("cuda", torch.bfloat16): loss = (teach.forward(m, z[j, 3-h:], a[j, 3-h:], head) - (Y[j] if head else nxt[j])).pow(2).mean()
                        o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); o.step(); lr.step()
                    m.eval(); g = teach.guess(m, zt, at, head); G[t, f] = [g.cpu() if head else teach.read(rd, p0, g)]; print(who, t, f, flush=True)
            G["before practice"] = [teach.read(rd, p0, teach.guess(U.model(), zt, at))]
        torch.save(dict(who=who, truth=see.moved(p0, p1).cpu(), wall=wall, seed=seed, guess=G), sys.argv[2])
    else:
        for file in sys.argv[2:]:
            r = torch.load(file, weights_only=False); t, wall, seed = r["truth"][:, 2].numpy(), r["wall"], r["seed"]; rng = np.random.default_rng(0); print(f"\n{r['who']}, share of the real turn in the guess")
            def parts(on):
                """Per scene: guess times truth for every cell, and truth squared."""
                on = on & (np.abs(t) > .5); ids, i = np.unique(seed[on], return_inverse=True); w = rng.integers(0, len(ids), (4000, len(ids))); b = np.bincount(i, t[on] ** 2)
                top = {k: np.bincount(i, np.mean([x[:, 2].numpy()[on] for x in v], 0) * t[on]) for k, v in r["guess"].items()}; return {k: (v.sum() / b.sum(), v[w].sum(1) / b[w].sum(1)) for k, v in top.items()}, on.sum()
            show = lambda x: "{:4.0f}% ({:.0f} to {:.0f})".format(x[0] * 100, *np.percentile(x[1], (2.5, 97.5)) * 100); w, n = parts(wall); f, k = parts(~wall); print(f"  {'':26s}{f'at walls ({n})':>20s}{f'far ({k})':>20s}")
            for c in w: print(f"  {c if isinstance(c, str) else f'taught {c[0]}, {c[1]:.1%}':26s}{show(w[c]):>20s}{show(f[c]):>20s}")
            v = lambda q, i: tuple(sum(s * q[c][j] for c, s in i.items()) for j in (0, 1)); lo, hi = AMOUNTS; A = {(x, hi): .5 for x in TAUGHT} | {(x, lo): -.5 for x in TAUGHT}; B = {("movement", x): .5 for x in AMOUNTS} | {("codes", x): -.5 for x in AMOUNTS}
            e, g = v(w, A), v(w, B); print(f"  examples {show(e)}, teaching {show(g)}, wall turns"); lead = tuple(x - y for x, y in zip(e, g)); lead = lead if lead[0] > 0 else tuple(-x for x in lead); print("  rule:", rule(e, g, lead), "| lead", show(lead))
            print("  more examples when taught codes", show(v(w, {("codes", hi): 1, ("codes", lo): -1})), "| when taught movement", show(v(w, {("movement", hi): 1, ("movement", lo): -1})))
