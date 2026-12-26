"""A frozen LeWorldModel that corrects its guesses from its own past surprises, inside the planner. The model's weights never change.
Memory: every step (touching the block or not) of the practice play from topup.py: what the block looked like from its own point of view (dot,
moves, nearby walls) and how the next picture differed from the guess, both read with where.py. For a new guess the most similar past steps are looked
up, the block is shifted and turned by their average surprise, and the change is put back into the code by a small net (reading -> code).
Doubt: when those similar past steps disagree, the corrected guess is doubtful. Doubt = how far their surprises lie from the correction made (px squared).
With --doubt the planner adds each plan's summed doubt to its distance from the goal, so between equal plans it takes the one it has been right about.
Outside help: the reader was trained on true positions, wall places and block shape are given, through-wall glitches are left out.
  python remember.py fit               fits the small net and picks the look-up settings on practice scenes kept apart (writes topup/remember.pt)
  python remember.py test [N...]       error on practice scenes never used, 1 and 5 steps ahead, with N memories
  python remember.py doubt N           sets how much doubt counts, from practice scenes kept apart (writes topup/doubt.pt), and tests it on scenes never used
  try_lewm.py --memory N [--doubt X]   plays goals with it; X = 1 counts doubt as set above, 2 = twice as much"""
import itertools, sys
import numpy as np, torch
import where
DIR = where.FILE.parent; FILE = DIR / "remember.pt"; DOUBT = DIR / "doubt.pt"; PI = torch.pi
WALL = ((-1., 0.), (0., -1.), (1., 0.), (0., 1.))
rot = lambda v, c, s: torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)   # board view to block view; with -s back again
angle = lambda y: torch.atan2(y[..., 5], y[..., 4])
wrap = lambda d: (d + PI) % (2 * PI) - PI
def net(): return torch.nn.Sequential(torch.nn.Linear(6, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 192))

def practice():
    """Codes and moves of all practice scenes, mixed in a fixed order: the last 600 test, the 600 before that settings, the rest memory."""
    D = [torch.load(f) for k in ("wall", "open") for f in sorted(DIR.glob(f"{k}_[0-9]*.pt"))]; Z, A, G = (torch.cat([d[k] for d in D]) for k in ("z", "a", "gap"))
    j = torch.randperm(len(Z), generator=torch.Generator().manual_seed(0)); return Z[j].cuda(), A[j].float().cuda(), G[j].cuda()
def steps(Z, A, G):
    """Every single step with up to 3 pictures before it: (codes, moves, next code, fine or glitch), grouped by number of pictures."""
    return [(torch.cat([Z[:, max(0, t-2):t+1] for t in ts]), torch.cat([A[:, max(0, t-2):t+1] for t in ts]), torch.cat([Z[:, t+1] for t in ts]), torch.cat([G[:, t] > -5 for t in ts])) for ts in ((0,), (1,), range(2, A.shape[1]))]

class Memory:
    def __init__(self, m, shape):
        self.m, self.L, self.rd = m, shape, where.reader(); self.on = True; self.doubt = 0; self.predict, self.encode_moves = m.predict, m.action_encoder.forward; self.back = net().cuda().eval().requires_grad_(False)
    def view(self, y, a):
        h = torch.nn.functional.normalize(y[:, 4:6], dim=-1); c, s = h[:, 0], h[:, 1]; K = where.corners(y, self.L); gap = torch.stack([K[..., 0] - 7, K[..., 1] - 7, 504 - K[..., 0], 504 - K[..., 1]], -1)
        near = (1 - gap.clamp(min=0) / 40).clamp(min=0) @ torch.tensor(WALL, device=y.device); c1, s1 = c[:, None], s[:, None]
        return [rot(y[:, :2] - y[:, 2:4], c, s), rot(a.reshape(len(a), -1, 2), c1, s1).flatten(1), rot(near, c1, s1).flatten(1)], c, s
    @torch.inference_mode()
    def learn(self, parts, n=None):
        F, S = [], []
        for z, a, z1, ok in parts:
            for i in range(0, len(z), 4096):
                q = slice(i, i + 4096); p = self.predict(z[q], self.encode_moves(a[q]))[:, -1]; now, g, y = self.rd(z[q][:, -1]), self.rd(p), self.rd(z1[q]); f, c, s = self.view(now, a[q][:, -1])
                k = ok[q]; F.append([x[k] for x in f]); S.append(torch.cat([rot((y[:, 2:4] - g[:, 2:4]) * 128, c, s), wrap(angle(y) - angle(g))[:, None]], -1)[k])
        F = [torch.cat(x) for x in zip(*F)]; S = torch.cat(S)
        if n: j = torch.randperm(len(S), generator=torch.Generator().manual_seed(1))[:n].cuda(); F, S = [x[j] for x in F], S[j]
        self.scale = [x.std(0).mean() * x.shape[1] ** .5 for x in F]; self.F, self.S = F, S; return self
    def settle(self, W, k, soft, amount): self.W, self.k, self.soft, self.amount = W, k, soft, amount; self.keys = torch.cat([x / s * w ** .5 for x, s, w in zip(self.F, self.scale, W)], -1); return self
    def correct(self, z, a, p):
        """Guess p for the step from the last code z with move a -> corrected reading, corrected code and doubt."""
        g = self.rd(p); f, c, s = self.view(self.rd(z), a); q = torch.cat([x / t * w ** .5 for x, t, w in zip(f, self.scale, self.W)], -1); d, i = (torch.cdist(q, self.keys) ** 2).topk(self.k, largest=False)
        w = torch.softmax(-d / self.soft, -1); e = self.amount * (w[..., None] * self.S[i]).sum(1); r = self.S[i] - e[:, None]
        doubt = (w * (r[..., :2].pow(2).sum(-1) + self.L.pow(2).sum(-1).mean() * r[..., 2].pow(2))).sum(1); t = angle(g) + e[:, 2]; y = torch.cat([g[:, :2], g[:, 2:4] + rot(e[:, :2], c, -s) / 128, t.cos()[:, None], t.sin()[:, None]], -1)
        n = torch.cat([g[:, :4], torch.nn.functional.normalize(g[:, 4:6], dim=-1)], -1); return y, p + self.back(y) - self.back(n), doubt
    def attach(self):
        """Makes the model itself use the memory: moves travel along with their codes, and the newest guess is corrected."""
        enc, pred = self.encode_moves, self.predict
        self.m.action_encoder.forward = lambda a, *r, **k: torch.cat([enc(a, *r, **k), a.float()], -1)
        def predict(z, act):
            p = pred(z, act[..., :-10])
            if self.on: _, new, d = self.correct(z[:, -1].float(), act[:, -1, -10:], p[:, -1].float()); self.doubt = self.doubt + d; p = torch.cat([p[:, :-1], new[:, None].to(p.dtype)], 1)
            return p
        self.m.predict = predict; return self
    def wary(self, strength):
        """After attach: a plan costs its distance from the goal (in code) plus strength x its summed doubt."""
        cost = self.m.get_cost
        def get_cost(info, plans): self.doubt = 0; c = cost(info, plans); return c + strength * self.doubt.reshape(c.shape).to(c.dtype)
        self.m.get_cost = get_cost; return self

def ready(m, shape, n):
    """The model with n memories in use, settings as fitted."""
    Z, A, G = practice(); M = Memory(m, shape); d = torch.load(FILE); M.back.load_state_dict(d["net"]); return M.learn(steps(Z[:-1200], A[:-1200], G[:-1200]), n).settle(*d["settings"])
def ahead(m, z, act, t, n):
    """Code guessed n steps after picture t, from that picture alone."""
    c = [z[:, t]]
    for q in range(n): c.append(m.predict(torch.stack(c[-3:], 1), act[:, max(t, t+q-2):t+q+1])[:, -1])
    return c[-1]
def err(M, y, t): return (where.corners(y, M.L) - where.corners(t, M.L)).norm(dim=-1).mean(-1)

if __name__ == "__main__":
    import topup as U, try_lewm as T
    e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; e.reset(seed=0); L = where.shape(e); m = U.model(); Z, A, G = practice(); print(f"{len(Z)} practice scenes of {A.shape[1]} steps")
    if sys.argv[1] == "fit":
        M = Memory(m, L); X = Z[:-1200].flatten(0, 1); Y = M.rd(X).detach(); Y = torch.cat([Y[:, :4], torch.nn.functional.normalize(Y[:, 4:6], dim=-1)], -1); torch.manual_seed(0); b = net().cuda(); N = 6000; o = torch.optim.AdamW(b.parameters(), 1e-3); S = torch.optim.lr_scheduler.CosineAnnealingLR(o, N)
        for _ in range(N): j = torch.randint(len(X), (1024,), device="cuda"); loss = (b(Y[j]) - X[j]).pow(2).mean(); o.zero_grad(); loss.backward(); o.step(); S.step()
        M.back.load_state_dict(b.state_dict()); x = Z[-1200:-600].flatten(0, 1)
        with torch.inference_mode(): y = M.rd(x); y = torch.cat([y[:, :4], torch.nn.functional.normalize(y[:, 4:6], dim=-1)], -1); print(f"small net: code rebuilt with {(M.back(y) - x).pow(2).mean() / x.var(0).mean():.0%} of its spread left over; reading it again is off by {err(M, M.rd(M.back(y)), y).mean():.1f} px")
        M.learn(steps(Z[:-1200], A[:-1200], G[:-1200]), 12000); Q = steps(Z[-1200:-600], A[-1200:-600], G[-1200:-600]); best = None
        with torch.inference_mode():
            P = [m.predict(z, m.action_encoder(a))[:, -1] for z, a, _, _ in Q]
            for w1, w2, k, soft, amount in itertools.product((.3, 1, 3), (.3, 1, 3), (8, 32), (.02, .1, .5), (.5, .75, 1)):
                M.settle((1, w1, w2), k, soft, amount); r = torch.cat([err(M, M.rd(M.correct(z[:, -1], a[:, -1], p)[1]), M.rd(z1))[ok] for (z, a, z1, ok), p in zip(Q, P)]).mean().item()
                if best is None or r < best[0]: best = (r, ((1, w1, w2), k, soft, amount))
            print(f"settings (weights of dot, moves, walls; neighbours; softness; amount): {best[1]}, {best[0]:.2f} px; without memory {torch.cat([err(M, M.rd(p), M.rd(z1))[ok] for (z, a, z1, ok), p in zip(Q, P)]).mean():.2f} px")
        torch.save({"net": M.back.state_dict(), "settings": best[1]}, FILE)
    elif sys.argv[1] == "doubt":
        M = ready(m, L, int(sys.argv[2])).attach(); rank = lambda x: x.argsort().argsort().float(); link = lambda x, y: torch.corrcoef(torch.stack([rank(x), rank(y)]))[0, 1]
        def look(q):
            """Every 5-step guess: summed doubt, squared code error, px error, how far the guess itself moves the block, at a wall."""
            z, act, gap = Z[q], m.action_encoder(A[q]), G[q]; R = []
            for t in range(6):
                M.doubt = 0; p, w = ahead(m, z, act, t, 5), z[:, t+5]; k = (gap[:, t:t+5] > -5).all(1)
                R.append(torch.stack([M.doubt, (p - w).pow(2).sum(-1), err(M, M.rd(p), M.rd(w)), err(M, M.rd(p), M.rd(z[:, t])), (gap[:, t:t+5] < 1.5).any(1).float()], 1)[k])
            return torch.cat(R).T
        with torch.inference_mode(): d, code, *_ = look(slice(-1200, -600)); u, codeT, px, moved, wall = look(slice(-600, None))
        strength = max(0, (torch.cov(torch.stack([d, code]))[0, 1] / d.var()).item()); torch.save(strength, DOUBT)
        print(f"strength {strength:.4f} code error squared per px squared of doubt; on average it adds {strength * u.mean():.1f} to a plan, real code error squared {codeT.mean():.1f}")
        for name, k in (("all", u > -1), ("at walls", wall > 0), ("elsewhere", wall == 0)):
            x, y, v = u[k], px[k], moved[k]; order = v.argsort().chunk(5); same = torch.stack([link(x[o], y[o]) for o in order]).mean(); hi, lo = zip(*[(y[o][x[o] >= x[o].median()].mean(), y[o][x[o] < x[o].median()].mean()) for o in order])
            print(f"5 steps ahead, {name} ({len(x)}): link doubt/px error {link(x, y):.2f}, among guesses that move the block equally far {same:.2f} (doubted half {torch.stack(hi).mean():.1f} px, trusted half {torch.stack(lo).mean():.1f})")
    else:
        z, a, gap = Z[-600:], A[-600:], G[-600:]
        for n in [0] + [int(x) for x in sys.argv[2:]]:
            m = U.model(); M = ready(m, L, n or 100).attach(); M.on = n > 0; out = []
            with torch.inference_mode():
                act = m.action_encoder(a); near, clean = {}, (gap > -5)
                for far in (1, 5):
                    E, wall, ok, moved = [], [], [], []
                    for t in range(0, 10 - far + 1):
                        y, w = M.rd(ahead(m, z, act, t, far)), M.rd(z[:, t+far]); E.append(err(M, y, w)); moved.append(err(M, M.rd(z[:, t]), w)); wall.append((gap[:, t:t+far] < 1.5).any(1)); ok.append(clean[:, t:t+far].all(1))
                    E, wall, ok, moved = map(torch.cat, (E, wall, ok, moved)); out.append(f"{far} ahead: " + ", ".join(f"{name} {E[ok & k].mean():.1f}" for name, k in (("at walls, moving", wall & (moved > 15)), ("elsewhere, moving", ~wall & (moved > 15)), ("block barely moves", moved <= 5))))
            print(f"{n:6d} memories, px | " + " | ".join(out), flush=True)
