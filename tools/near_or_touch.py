"""Is LeWorldModel bad NEAR walls (location) or bad at TOUCHING them (contact)?
Each scene is one push, made in open space, then slid as a whole so that the block's closest approach to a wall is
60, 20 or 4 px, or so that it would go 16 px into the wall (touch). Moves are relative, so all but touch are the same push.
Every place is scored on the same 5-step window: the first one where the wall changes the block's path in 'touch'.
Rule fixed before running (error / real change, scenes resampled 4000 times):
  location = gap 4 - open,  contact = touch - gap 4.  The larger one is the cause if its 95% range is above 0.
Caution, learned afterwards: the code itself changes less near walls, so error / change can rise there while the raw error falls.
Read both; pressed.py scores in pixels instead. The gap is the closest approach of the whole push, not of the scored window.
"""
import argparse, json
import gymnasium as gym, numpy as np, torch
import try_lewm as T
from why_fail import code, d, imagine
LO, HI, R = 7, 504, 15                                     # wall faces, dot radius
PLACES = ("open", "gap 60", "gap 20", "gap 4", "touch")

def run(e, state, acts=None, rng=None, walls=True, film=False):
    """Play moves (or invent them) and return block corners, dot, pose at every step."""
    e.reset(seed=0, options={"state": state}); e.__dict__.pop("_aim", None)
    if not walls: e.space.remove(*[s for s in e.space.shapes if s.body is e.space.static_body])
    def look():
        o = e._get_obs(); return [np.array([e.block.local_to_world(p) for sh in e.block.shapes for p in sh.get_vertices()]), o[:2].copy(), o[2:5].copy()]
    log, pics, made = [look()], [T.pic(e)] if film else [], []
    for t in range(25):
        a = acts[t] if acts is not None else T.clumsy(e, rng); e.step(a); made.append(a); log.append(look())
        if film and t % 5 == 4: pics.append(T.pic(e))
    return [np.array(x) for x in zip(*log)], np.array(made), pics

def scene(e, seed):
    """One push in open space and the shift for each place, or None if it does not suit."""
    rng = np.random.default_rng(seed); th, r = rng.uniform(0, 2*np.pi), rng.uniform(70, 110)
    s = np.array([256 + r*np.cos(th), 256 + r*np.sin(th), 256, 256, rng.uniform(0, 2*np.pi), 0, 0])
    (V, A, P), acts, _ = run(e, s, rng=rng, walls=False)
    best = None
    for ax in (0, 1):
        for sg in (-1, 1):
            ext = (sg * V[:, :, ax]).max(1); dot = (sg * A[:, ax]).max() + R
            if ext.max() - ext[0] >= 25 and dot < ext.max() - 20 and (best is None or ext.max() - ext[0] > best[0]): best = (ext.max() - ext[0], ax, sg, ext.max())
    if best is None: return None
    _, ax, sg, top = best; both = np.concatenate([V.reshape(-1, 2), A - R, A + R]); mid = 255.5 - (both.min(0) + both.max(0)) / 2
    if (np.ptp(both, 0) > 370).any(): return None
    face, out = (HI if sg > 0 else -LO), {"open": mid}
    for name, gap in (("gap 60", 60), ("gap 20", 20), ("gap 4", 4), ("touch", -16)):
        sh = mid.copy(); sh[ax] = sg * (face - gap - top); out[name] = sh
    return s, acts, P, out

if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--n", type=int, default=300); q.add_argument("--speed", type=float, default=.5); q.add_argument("--seed", type=int, default=20000); q = q.parse_args()
    T.SPEED = q.speed; m = T.load_pretrained(str(T.DATA / "hf_pusht")).cuda().eval().requires_grad_(False)
    e = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; rows, seed, drift = [], q.seed, []
    while len(rows) < q.n and seed < q.seed + 40 * q.n:
        sc = scene(e, seed); seed += 1
        if sc is None: continue
        s, acts, P, shifts = sc; got = {}
        for name in PLACES:
            s2 = s.copy(); s2[:4] += np.tile(shifts[name], 2)
            (V, A, Q), _, pics = run(e, s2, acts, film=True)
            off = np.abs(Q[:, :2] - P[:, :2] - shifts[name]).max(1); got[name] = (V, A, Q, pics, off)
        hit = np.nonzero(got["touch"][4] > 1)[0]
        if not len(hit) or hit[0] == 0: continue
        w = (hit[0] - 1) // 5; drift.append(max(got[n][4].max() for n in PLACES[:-1])); row = dict(seed=seed - 1, window=int(w))
        a = torch.from_numpy(T.moves(acts)).float()[None].cuda(); h = max(0, w - 2)
        for name in PLACES:
            z = code(m, got[name][3]); Q = got[name][2]
            with torch.inference_mode(): p = m.predict(z[None, h:w+1], m.action_encoder(a[:, h:w+1]))[0, -1]
            step, end = z[w+1] - z[w], z[-1] - z[0]; im = imagine(m, got[name][3][0], acts)[-1]
            row[name] = dict(err=d(p, z[w+1]).item(), real=step.pow(2).sum().item(), along=(p - z[w]).dot(step).item(),
                             err25=d(im, z[-1]).item(), real25=end.pow(2).sum().item(), along25=(im - z[0]).dot(end).item(),
                             px=float(np.linalg.norm(Q[5*w+5, :2] - Q[5*w, :2])), turn=float(abs(np.degrees((Q[5*w+5, 2] - Q[5*w, 2] + np.pi) % (2*np.pi) - np.pi))))
        rows.append(row)
    json.dump(rows, open(T.DATA / f"out/near_or_touch_{q.speed}_{q.seed}.json", "w"))
    print(f"speed {q.speed}: {len(rows)} scenes from {seed - q.seed} tries; largest path difference between non-touching places {max(drift):.2f} px (median {np.median(drift):.3f})")
    G = {k: np.array([[r[n][k] for n in PLACES] for r in rows]) for k in rows[0]["open"]}; rng = np.random.default_rng(0)
    def line(lab, x): print(f"  {lab:34s}" + "".join(f"{v:9.2f}" for v in x))
    print(" " * 36 + "".join(f"{n:>9s}" for n in PLACES)); line("block really moved, px", G["px"].mean(0)); line("block really turned, deg", G["turn"].mean(0))
    for sfx, lab in (("", "5-step guess"), ("25", "25 steps imagined")):
        E, Z, L = G["err"+sfx], G["real"+sfx], G["along"+sfx]
        line(lab + ": error", E.mean(0)); line(lab + ": real change", Z.mean(0)); line(lab + ": error/change", E.sum(0) / Z.sum(0)); line(lab + ": share of change seen", L.sum(0) / Z.sum(0))
        i = rng.integers(0, len(E), (4000, len(E))); rel = E[i].sum(1) / Z[i].sum(1); raw = E[i].mean(1)
        for kind, b, x in (("error/change", rel, E.sum(0) / Z.sum(0)), ("raw error", raw, E.mean(0))):
            for what, u, v in (("location", 3, 0), ("contact", 4, 3)):
                lo, hi = np.percentile(b[:, u] - b[:, v], (2.5, 97.5)); print(f"    {what:9s}{kind:13s}{x[u]-x[v]:+7.2f}  95% {lo:+.2f} to {hi:+.2f}")
