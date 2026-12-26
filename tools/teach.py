"""Why does a small net learn wall turns better than the model does?  One thing changed at a time, same practice steps, same test pushes (see.py).
  net, movement      the small net of see.py, newest code + push, taught the true movement (its row "1 code + push")
  net, code          the same net, inputs and training, but taught the next code like the model; its movement is read from the guessed code
  model, code        the model's own guessing part, started from the original weights, taught the next code on the same steps, as many as the net saw
  model, code, 1 picture    the same with the newest picture and push only, as the net has them
  model, movement    as "model, code", but taught the true movement through one extra layer: can this design do it at all?
"model, code" is also scored on the way, to see whether more practice keeps helping. 
"model, both" is for playing goals: the planner needs codes, so it is taught the next code as in "model, code" and, on top, that where.py must read the same
block place and angle in its guess as in the real next picture. Both parts are at their best for the true next code. Because a guess could learn to please
that one reader, "second reader" scores it with a new net that was never used in training. model-both and model-code save their weights as a playable model.
Before, topup.py gave the model 6000 rounds of 128 windows at a
learning rate of 5e-5; here it gets 5000 rounds of 1024 steps at up to 2e-4 (the net: 5e-4). Only practice scenes, no human ones, so this is a test of
learning and not a better model: what it forgets elsewhere is not checked.
Not the same between net and model, so keep it in mind: the net guesses the CHANGE of the code, the model the next code outright; "model, movement" has one
new layer in place of the model's last small net, so a bad score there would not prove that the design can't do it. One run each for the model, two for the net.
  python teach.py net|model-code|model-code-1|model-movement|model-both OUT.pt      then  python see.py show OUT.pt..."""
import sys
import numpy as np, torch
import see, topup as U, where
ROUNDS, BATCH, MARKS = 5000, 1024, (250, 1000, 2500); ALLOW = 3; WEIGHT = .05      # of the block part, fixed before the first run

def split(z, a):
    """Steps grouped by how many pictures they have (empty places hold zeros), at most ALLOW: lists of row numbers."""
    n = (z.abs().sum(-1) > 0).sum(1).clamp(max=ALLOW); return [(h, torch.nonzero(n == h)[:, 0]) for h in (1, 2, 3)]
def guessing(m): return [p for k in (m.predictor, m.action_encoder, m.pred_proj) for p in k.parameters()]
def guess(m, z, a, head=None):
    """Guessed next code for padded steps, each with its real number of pictures; with a head, the movement instead."""
    out = None
    with torch.inference_mode():
        for h, i in split(z, a):
            for j in i.split(4096) if len(i) else ():
                p = forward(m, z[j, 3-h:], a[j, 3-h:], head).float(); out = p.new_zeros(len(z), p.shape[1]) if out is None else out; out[j] = p
    return out.clone()
def forward(m, z, a, head):
    e = m.action_encoder(a)
    return m.predict(z, e)[:, -1] if head is None else head(m.predictor(z, e)[:, -1])
def read(rd, p0, code):
    """Movement (units of see.moved) read from a guessed code."""
    y = torch.cat([rd(c) for c in code.split(4096)]); return see.moved(p0, torch.cat([y[:, :4] * 128 + 256, torch.atan2(y[:, 5], y[:, 4])[:, None]], 1)).detach().cpu()

def block(y): return torch.cat([y[:, 2:4] * 128 / 20, torch.nn.functional.normalize(y[:, 4:6], dim=-1) * 180 / torch.pi / 10], 1)      # squared differences as in see.moved: 20 px, 10 degrees

def small(X, Y, held, T, seed, draw=None):
    """The net and training of see.learn with any number of outputs; draw() may pick the rows (of those not held) instead of an even draw."""
    torch.manual_seed(seed); mid, wide = X[~held].mean(0), X[~held].std(0) + 1e-6; X, T, n = (X - mid) / wide, (T - mid) / wide, 1024
    b = torch.nn.Sequential(torch.nn.Linear(X.shape[1], n), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(n, n), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(n, n), torch.nn.GELU(), torch.nn.Linear(n, Y.shape[1])).cuda()
    o = torch.optim.AdamW(b.parameters(), 5e-4, weight_decay=.05); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, ROUNDS); x, y, xv, yv, best = X[~held], Y[~held], X[held], Y[held], (1e9, None)
    for i in range(ROUNDS):
        j = torch.randint(len(x), (BATCH,), device="cuda") if draw is None else draw(); loss = (b(x[j]) - y[j]).pow(2).mean(); o.zero_grad(); loss.backward(); o.step(); s.step()
        if i % 250 == 249:
            b.eval()
            with torch.no_grad(): v = (b(xv) - yv).pow(2).mean().item()
            if v < best[0]:
                with torch.no_grad(): best = (v, torch.cat([b(t) for t in T.split(8192)]))
            b.train()
    return best[1]

if __name__ == "__main__":
    what, out = sys.argv[1:3]; rd = where.reader(); W, zt, at, p0, p1, wall, seed, L = see.pushes(); z, a, q0, q1, held = see.practice(); Y = see.moved(q0, q1); G = {}
    nxt = []      # the true next code of every practice step, in the order of see.practice
    for f in see.FILES:
        d = torch.load(f)
        for t in range(d["a"].shape[1]): nxt.append(d["z"][d["gap"][:, t] > -5, t+1])
    nxt = torch.cat(nxt).float().cuda(); assert len(nxt) == len(z); real = torch.stack([x[4] for x in W]).float().cuda()
    def note(name, code): G[name] = [read(rd, p0, code)]; e = (code - real).pow(2).sum(-1).cpu().numpy(); print(f"{name}: code error at walls {e[wall].mean():.2f}, far {e[~wall].mean():.2f}", flush=True)
    if what == "net":
        X, T = (torch.cat([u[:, -1], v[:, -1]], 1) for u, v in ((z, a), (zt, at))); now = zt[:, -1]
        for s in range(2): note(f"net, code {s}", now + small(X, nxt - z[:, -1], held, T, s))
        G["net, code"] = [G.pop(f"net, code {s}")[0] for s in range(2)]
    elif what.startswith("model"):
        ALLOW = 1 if what.endswith("-1") else 3; tag = ", 1 picture" if ALLOW == 1 else ""
        torch.manual_seed(0); m = U.model(); [p.requires_grad_(True) for p in guessing(m)]; ask, both = what == "model-movement", what == "model-both"; head = torch.nn.Linear(192, 3).cuda() if ask else None; P = guessing(m) + (list(head.parameters()) if ask else [])
        if not ask: note(f"model, {what.split('-')[1]}{tag}, round 0", guess(m, zt, at))
        o = torch.optim.AdamW(P, 2e-4, weight_decay=1e-3); s = torch.optim.lr_scheduler.OneCycleLR(o, 2e-4, ROUNDS, pct_start=.05); groups = [(h, i[~held[i]]) for h, i in split(z, a)]; odds = torch.tensor([float(len(i)) for _, i in groups]); m.predictor.train()
        for r in range(ROUNDS):
            h, i = groups[torch.multinomial(odds, 1).item()]; j = i[torch.randint(len(i), (BATCH,), device="cuda")]
            with torch.autocast("cuda", torch.bfloat16): p = forward(m, z[j, 3-h:], a[j, 3-h:], head); loss = (p - (Y[j] if ask else nxt[j])).pow(2).mean()
            if both: loss = loss + WEIGHT * (block(rd(p.float())) - block(rd(nxt[j]))).pow(2).sum(1).mean() / 3
            o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); o.step(); s.step()
            if r + 1 in (*MARKS, ROUNDS):
                m.eval(); name = f"model, {what.split('-')[1]}{tag}, round {r+1}"
                if ask: G[name] = [guess(m, zt, at, head).cpu()]
                else: note(name, guess(m, zt, at))
                v = (guess(m, z[held], a[held], head) - (Y if ask else nxt)[held]).pow(2).mean().item(); print(f"{name}: error on held scenes {v:.4f}", flush=True); m.predictor.train()
        m.eval()
        if what in ("model-both", "model-code"):
            import shutil
            C = guess(m, zt, at); second = small(z[:, -1], block(where.target(q0[:, :5])), held, torch.cat([C, real]), 7); n = len(C); back = lambda y: see.moved(p0, torch.cat([y[:, :2] * 0, y[:, :2] * 20 + 256, torch.atan2(y[:, 3], y[:, 2])[:, None]], 1)).cpu()
            G[f"model, {what[6:]}, second reader"], G["true next code, second reader"] = [back(second[:n])], [back(second[n:])]
            d = U.OUT / f"teach_{what[6:]}/hf_pusht"; d.mkdir(parents=True, exist_ok=True); (d.parent / "out").mkdir(exist_ok=True); shutil.copy(U.HOME / "hf_pusht/config.json", d); torch.save(m.state_dict(), d / "weights.pt")
            demo = U.check(True); print(f"human demonstrations, error against change: {U.error(U.model(), *demo):.3f} before, {U.error(m, *demo):.3f} after", flush=True)
    else: sys.exit(__doc__)
    torch.save({"truth": see.moved(p0, p1).cpu(), "p0": p0.cpu(), "p1": p1.cpu(), "wall": wall, "seed": seed, "L": L.cpu(), "guess": G}, out)
