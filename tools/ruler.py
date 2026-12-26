"""Does the way plans are scored hide the gain of better wall guesses?  The planner compares codes after 25 moves; "both" (fix.py) improved the block's place
and turn, not those codes.  Same models of fix.py, same goals, same search draws, no training of the models; only the score of a plan changes:
  codes      distance between imagined code and goal code, as shipped (the games of fix.py)
  positions  dot, block and angle read from both codes, scored by the game's own winning rule (the larger of px and degrees, as in blame.py)
The reader is a new small net, taught here on real codes of the practice scenes. where.py's reader must not be used: "both" was trained to please it.
That lowers the favour to "both" but does not remove it: the new one learns from the same eyes and scenes. It has never seen imagined codes, and it is told the answer in positions, so this is a measuring tool and not a cure.
Rule fixed before the first full run: scoring hides the gain if (both minus neither with positions) minus (both minus neither with codes) has a 95% range
(drawing goals and training runs) above zero AND both minus neither with positions has one above zero too; without the second there is no gain to hide.
(The second half added after review, before any result.)  The ranges understate the luck of training, there are three runs.  Yes would not show that the codes are the root, only that this score does not use what was gained.
  python ruler.py run OUT.pt WAY:SEED...  [--goals N]      python ruler.py show OUT.pt FIX.pt..."""
import argparse
import numpy as np, torch
import look, see, topup as U, where
T = U.T

def judge():
    """New reader: code to (dot, block, cos, sin) as in where.target, best round on held scenes; and its middle errors there."""
    z, _, now, _, held = see.practice(); X, Y = z[:, -1], where.target(now[:, :5]); torch.manual_seed(77); mid, wide = X[~held].mean(0), X[~held].std(0) + 1e-6; x, y, xv, yv = (X[~held] - mid) / wide, Y[~held], (X[held] - mid) / wide, Y[held]
    b = torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.SiLU(), torch.nn.Linear(512, 512), torch.nn.SiLU(), torch.nn.Linear(512, 6)).cuda(); o = torch.optim.AdamW(b.parameters(), 1e-3, weight_decay=.05); lr = torch.optim.lr_scheduler.CosineAnnealingLR(o, 6000); best = (1e9, None)
    for i in range(6000):
        j = torch.randint(len(x), (1024,), device="cuda"); loss = (b(x[j]) - y[j]).pow(2).mean(); o.zero_grad(); loss.backward(); o.step(); lr.step()
        if i % 250 == 249:
            with torch.no_grad(): v = (b(xv) - yv).pow(2).mean().item()
            if v < best[0]: best = (v, {k: w.clone() for k, w in b.state_dict().items()})
    b.load_state_dict(best[1]); b.requires_grad_(False); read = lambda c: b((c.float() - mid) / wide)
    with torch.no_grad(): p = read(X[held])
    return read, [(p[:, i] - yv[:, i]).norm(dim=1).median().item() * 128 for i in (slice(0, 2), slice(2, 4))] + [turn(p, yv).median().item()]
def turn(p, q): d = torch.atan2(p[..., 5], p[..., 4]) - torch.atan2(q[..., 5], q[..., 4]); return ((d + torch.pi) % (2 * torch.pi) - torch.pi).abs().rad2deg()
def score(read):
    def criterion(info):
        p, g = read(info["predicted_emb"][..., -1, :]), read(info["goal_emb"][..., -1, :]); return torch.maximum((p[..., :4] - g[..., :4]).norm(dim=-1) * 128, turn(p, g))
    return criterion

def verdict(now, r):
    """now = both minus neither with positions, r = that minus the same with codes: (value, low, high)."""
    return "scoring hides a gain" if now[1] > 0 and r[1] > 0 else "no gain to hide" if now[0] <= 0 else "not shown"

if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("cmd"); q.add_argument("files", nargs="+"); q.add_argument("--goals", type=int); q = q.parse_args()
    if q.cmd == "run":
        out, *jobs = q.files; read, miss = judge(); print("new reader, middle errors on held scenes: dot {:.1f} px, block {:.1f} px, turn {:.1f} degrees".format(*miss), flush=True); res = []
        ids = torch.load(look.D / "fix_0.pt", weights_only=False)[0]["goals"][:q.goals]; every = {r["seed"]: r for r in torch.load(look.D / "lost_original.pt", weights_only=False)["rows"]}; rows = [every[i] for i in ids]; E = [T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped for _ in range(min(50, len(rows)))]
        for job in jobs:
            way, seed = job.split(":"); m = U.model(U.OUT / f"fix_{way}_{seed}/hf_pusht"); m.criterion = score(read)
            won = np.concatenate([look.play(m, E[:len(rows[i:i+50])], rows[i:i+50], "blind", 1 + i // 50) for i in range(0, len(rows), 50)]); res.append(dict(way=way, seed=int(seed), won=won, goals=ids, miss=miss)); torch.save(res, out); print(job, "won", int((won > 0).sum()), "of", len(won), flush=True)
    else:
        N = {(r["way"], r["seed"]): r for f in q.files if "ruler" in f for r in torch.load(f, weights_only=False)}; C = {(r["way"], r["seed"]): r for f in q.files if "ruler" not in f for r in torch.load(f, weights_only=False)}; G = next(iter(C.values())); seeds = sorted({s for _, s in N}); rng = np.random.default_rng(0)
        assert all(N[k]["goals"] == C[k]["goals"] for k in N); w = {(n, a): np.array([D[a, s]["won"] > 0 for s in seeds], float) for n, D in (("codes", C), ("positions", N)) for a in ("neither", "both")}; print(f"{len(G['goals'])} goals, training runs {seeds}")
        for (n, a), x in w.items(): print(f"  {n:10s}{a:8s}won {x.sum(1).astype(int).tolist()}, at walls {x[:, G['gap'] < 5].sum(1).astype(int).tolist()}")
        def draw(f):
            """f(goals, runs of neither, runs of both) on the real sample and on 10000 drawn ones; the same goals and runs for both scores."""
            n, k = len(G["goals"]), len(seeds); d = [f(rng.integers(0, n, n), rng.integers(0, k, k), rng.integers(0, k, k)) for _ in range(10000)]; return f(np.arange(n), np.arange(k), np.arange(k)) * 100, *(np.percentile(d, (2.5, 97.5)) * 100)
        gain = lambda n: lambda g, i, j: w[n, "both"][j][:, g].mean() - w[n, "neither"][i][:, g].mean(); swap = lambda a: lambda g, i, j: (w["positions", a] - w["codes", a])[i][:, g].mean()
        now = draw(gain("positions"))
        for t, f in (("both minus neither, codes", gain("codes")), ("both minus neither, positions", gain("positions")), ("neither: positions minus codes", swap("neither")), ("both: positions minus codes", swap("both"))): print("  {}: {:+.1f} points ({:+.1f} to {:+.1f})".format(t, *draw(f)))
        r = draw(lambda g, i, j: gain("positions")(g, i, j) - gain("codes")(g, i, j)); print("  difference of the two gains: {:+.1f} points ({:+.1f} to {:+.1f})  rule: {}".format(*r, verdict(now, r)))
