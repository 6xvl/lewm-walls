"""How much of the block's next turn can be worked out from what the frozen eyes see plus the push, and how much of it does the model itself guess?
Small nets learn true movement (shift and turn over one 5-step push) from the practice scenes of topup.py. They differ only in what they are given:
  push only, picture only      controls: neither should be enough alone
  1 code + push, 3 codes + push    the model's own view, newest picture or up to three
  read + push                  dot, block and angle as where.py reads them from the newest code, also seen from the block, with the walls
  true + push                  the same from the game itself, plus the dot's speed: about the best such a net can do with this much practice
All are tested on the pushes of pressed.py (other scenes, block moved 15 to 40 px), next to the guesses of the models themselves.
share = guessed movement along the true one (slope of guess on truth, 100% = right size on average); explained = 1 - squared error / squared movement.
The nets are taught the movement itself; the models are taught to guess codes. So a gap shows what the view allows, not what the model was asked for.
  python see.py replay FILE            plays a practice file again without pictures and saves the true positions (truth_FILE); must give the same moves
  python see.py learn OUT.pt NAME...   teaches the nets (two seeds each), keeps their guesses for the test pushes;  python see.py show OUT.pt..."""
import json, sys, types
import numpy as np, torch
import topup as U, where
from remember import Memory
D = U.OUT; HOMES = D / "heads"; GIVEN = {"push only": ("push",), "picture only": ("codes",), "1 code + push": ("code", "push"), "3 codes + push": ("codes", "pushes"), "read + push": ("read",), "true + push": ("true", "speed")}
FILES = sorted(f for k in ("wall", "open") for f in D.glob(f"{k}_[0-9]*.pt")); STEPS, SEEDS = 5000, 2
turned = lambda d: (d + torch.pi) % (2 * torch.pi) - torch.pi

def given(names, z, a, now, L):
    """Inputs of the nets: z and a are the codes and pushes of up to 3 pictures (0 where there was none), now = true state."""
    ns = types.SimpleNamespace(L=L); view = lambda y: torch.cat([y[:, :4], torch.nn.functional.normalize(y[:, 4:6], dim=-1), a[:, -1], *Memory.view(ns, y, a[:, -1])[0]], 1)
    make = {"push": lambda: a[:, -1], "pushes": lambda: a.flatten(1), "code": lambda: z[:, -1], "codes": lambda: z.flatten(1), "read": lambda: view(torch.cat([RD(q) for q in z[:, -1].split(8192)])), "true": lambda: view(where.target(now[:, :5])), "speed": lambda: now[:, 5:7] / 100}
    return torch.cat([make[n]() for n in names], 1)
def moved(p0, p1): return torch.cat([(p1[:, 2:4] - p0[:, 2:4]) / 20, turned(p1[:, 4:5] - p0[:, 4:5]) * 180 / torch.pi / 10], 1)
def pad(x): return torch.cat([x.new_zeros(len(x), 3 - x.shape[1], x.shape[2]), x], 1)

def practice():
    """Every single practice step, glitches left out: codes, pushes, true state before and after, and whether its scene is kept to choose when to stop."""
    out = []
    for f in FILES:
        d = torch.load(f); P = torch.load(D / f"truth_{f.name}"); z, a, held = d["z"].float(), d["a"], torch.arange(len(d["z"])) % 10 == 0
        for t in range(a.shape[1]): k = d["gap"][:, t] > -5; h = max(0, t - 2); out.append((pad(z[k, h:t+1]), pad(a[k, h:t+1]), P[k, t], P[k, t+1], held[k]))
    return [torch.cat(x).cuda() for x in zip(*out)]
def pushes():
    """The test pushes: codes, pushes, true states, wall or far, scene; and the windows as the models want them."""
    W, wall, seed = [], [], []
    for f in sorted((HOMES / "original/out").glob("pressed_0.5_*.json")):
        w = torch.load(f.with_name(f"windows_{f.stem[8:]}.pt"), weights_only=False); L = w["L"].cuda()
        for r, x in zip(json.load(open(f)), w["win"]):
            if 15 <= r[2] < 40 and r[1] in (0, 2, 3, 4): W.append(x); wall.append(r[1] != 0); seed.append(r[0])
    st = lambda i: torch.tensor(np.stack([x[i] for x in W]), dtype=torch.float32).cuda(); return W, torch.cat([pad(x[0][None].float()) for x in W]).cuda(), torch.cat([pad(x[1][None]) for x in W]).cuda(), st(2), st(3), np.array(wall), np.array(seed), L

def learn(X, Y, held, T, seed):
    torch.manual_seed(seed); mid, wide = X[~held].mean(0), X[~held].std(0) + 1e-6; X, T = (X - mid) / wide, (T - mid) / wide; n = 1024; best = (1e9, None)
    b = torch.nn.Sequential(torch.nn.Linear(X.shape[1], n), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(n, n), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(n, n), torch.nn.GELU(), torch.nn.Linear(n, 3)).cuda()
    o = torch.optim.AdamW(b.parameters(), 5e-4, weight_decay=.05); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, STEPS); x, y, xv, yv = X[~held], Y[~held], X[held], Y[held]
    for i in range(STEPS):
        j = torch.randint(len(x), (1024,), device="cuda"); loss = (b(x[j]) - y[j]).pow(2).mean(); o.zero_grad(); loss.backward(); o.step(); s.step()
        if i % 250 == 249:
            b.eval()
            with torch.no_grad(): v = (b(xv) - yv).pow(2).mean().item(); best = min(best, (v, i, b(T)), key=lambda q: q[0]) if best[1] is not None else (v, i, b(T))
            b.train()
    return best[2].cpu(), best[0], best[1]

@torch.inference_mode()
def own(W, p0, L):
    """What the models themselves guess, read from their guessed code: the original, with 40000 surprise memories, and the averaged trained one."""
    from remember import ready
    out = {}
    for name, home in (("original", U.HOME / "hf_pusht"), ("original + memory", U.HOME / "hf_pusht"), ("averaged model", HOMES / "average/hf_pusht")):
        m = U.model(home)
        if "memory" in name: ready(m, L, 40000).attach()
        y = torch.cat([RD(m.predict(x[0][None].cuda().float(), m.action_encoder(x[1][None].cuda()))[:, -1].float()) for x in W])
        p = torch.cat([y[:, :4] * 128 + 256, torch.atan2(y[:, 5], y[:, 4])[:, None]], 1); out[name] = [moved(p0, p).cpu()]
    return out

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "replay":
        import try_lewm as T
        f = D / sys.argv[2]; d = torch.load(f); kind, first = f.stem.split("_"); e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; out = []
        for i in range(len(d["z"])):
            rng = np.random.default_rng(int(first) + i); T.SPEED = rng.choice([.2, .5]); U.start(e, rng, kind == "wall"); e.__dict__.pop("_aim", None); P, acts = [e._get_obs()], []
            for t in range(50):
                x = T.clumsy(e, rng); e.step(x); acts.append(x)
                if t % 5 == 4: P.append(e._get_obs())
            assert np.abs(T.moves(np.array(acts)) - d["a"][i].numpy()).max() < 1e-4, f"scene {i} played differently"; out.append(np.array(P)[:, :7])
        torch.save(torch.tensor(np.array(out), dtype=torch.float32), D / f"truth_{f.name}"); print(f.name, len(out), "scenes, same moves")
    elif cmd == "learn":
        RD = where.reader(); W, zt, at, p0, p1, wall, seed, L = pushes(); z, a, q0, q1, held = practice(); Y = moved(q0, q1); res = {"truth": moved(p0, p1).cpu(), "p0": p0.cpu(), "p1": p1.cpu(), "wall": wall, "seed": seed, "L": L.cpu(), "guess": {}}
        for name in sys.argv[3:]:
            if name == "models": res["guess"] |= own(W, p0, L); continue
            with torch.inference_mode(): X, T = given(GIVEN[name], z, a, q0, L), given(GIVEN[name], zt, at, p0, L)
            r = [learn(X.clone(), Y, held, T.clone(), s) for s in range(SEEDS)]; res["guess"][name] = [x[0] for x in r]; print(f"{name}: {len(X)} practice steps, error on held scenes {[round(x[1], 3) for x in r]}, best at step {[x[2] + 1 for x in r]}", flush=True)
        torch.save(res, sys.argv[2])
    else:
        R = [torch.load(f, weights_only=False) for f in sys.argv[2:]]; r = R[0]; G = {k: v for x in R for k, v in x["guess"].items()}; wall, seed = r["wall"], r["seed"]
        c = where.corners(where.target(r["p1"]), r["L"]); N = torch.tensor([[-1., 0], [0, -1], [1, 0], [0, 1]])[torch.cat([c.amin(-2) - 7, 504 - c.amax(-2)], -1).argmin(-1)]; S = torch.stack([-N[:, 1], N[:, 0]], -1)
        def split(g): return torch.stack([(g[:, :2] * 20 * N).sum(-1), (g[:, :2] * 20 * S).sum(-1), g[:, 2] * 10], -1).numpy()   # into the nearest wall px, along it px, turn degrees
        t = split(r["truth"]); order = [k for k in (*GIVEN, "original", "original + memory", "averaged model") if k in G]; order += [k for k in G if k not in order]
        def spread(on, f, rng):
            ids, i = np.unique(seed[on], return_inverse=True); w = rng.integers(0, len(ids), (2000, len(ids))); parts = [np.bincount(i, x) [w].sum(1) for x in f]; return np.percentile(parts[0] / parts[1], (2.5, 97.5))
        for title, on in (("AT A WALL", wall), ("FAR", ~wall)):
            big = on & (np.abs(t[:, 2]) > 5); print(f"\n{title}: {on.sum()} pushes, {big.sum()} with a turn over 5 degrees\n  {'given':29s}{'share of turn (95%)':>24s}{'turn explained':>16s}{'turn error':>12s}{'share into / along':>22s}")
            for k in order:
                g = np.stack([split(x) for x in G[k]]); sh = lambda j, q: (g[:, q, j] * t[q, j]).sum() / (t[q, j] ** 2).sum() / len(g); a, b = spread(big, ((g[:, big, 2] * t[big, 2]).mean(0), t[big, 2] ** 2), np.random.default_rng(0))
                print(f"  {k:29s}{sh(2, big):8.0%} ({a:.0%} to {b:.0%}){'':3s}{1 - ((g[:, on, 2] - t[on, 2]) ** 2).mean(0).sum() / (t[on, 2] ** 2).sum():12.0%}{np.abs(g[:, on, 2] - t[on, 2]).mean():12.1f}{sh(0, on):12.0%} / {sh(1, on):.0%}")
