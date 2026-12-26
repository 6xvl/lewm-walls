"""Follow-up to what_breaks.py: is the wall link real, or only because blocks at walls move less?"""
import json
import gymnasium as gym, numpy as np, torch
import try_lewm as T
from what_breaks import auc, track
from why_fail import code, d, imagine
m = T.load_pretrained(str(T.DATA / "hf_pusht")).cuda().eval().requires_grad_(False)
e = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped
G, P = [], []
for sp in (.5, .2):
    T.SPEED = sp
    for sd in range(6000, 6260):                      # new goals again
        s = T.situation(e, sd)
        if s["pushed"] < 20: continue
        z = code(m, s["frames"][::5]); t = track(e, s); sc = d(z[0], z[-1]).item()
        G.append((t[:, 2].mean(), sc, d(imagine(m, s["frames"][0], s["acts"])[-1], z[-1]).item()))
        a = torch.from_numpy(T.moves(s["acts"])).float()[None].cuda()
        with torch.inference_mode():
            for k in range(5):
                h = max(0, k - 2); p = m.predict(z[None, h:k+1], m.action_encoder(a[:, h:k+1]))[0, -1]; ev = t[5*k:5*k+5]
                P.append((ev[:, 2].max(), ev[:, 3].max(), d(p, z[k+1]).item(), d(z[k], z[k+1]).item(), d(p, z[k]).item()))
G, P = np.array(G), np.array(P)
print(f"{len(G)} new goals. Same start-to-goal distance (4 equal groups), raw error at the end: wall / no wall (counts)")
for i in np.array_split(np.argsort(G[:, 1]), 4):
    g = G[i]; w = g[:, 0] > 0
    print(f"  distance {g[:,1].min():6.1f} to {g[:,1].max():6.1f}: {np.median(g[w,2]):6.1f} / {np.median(g[~w,2]):6.1f}  ({w.sum()}, {(~w).sum()})")
print("dot touching block, similar REAL change: error wall / free, and imagined change divided by real change wall / free")
c = P[P[:, 1] > 0]
for lo, hi in ((0, 3), (3, 8), (8, 20), (20, 60), (60, 999)):
    g = c[(c[:, 3] >= lo) & (c[:, 3] < hi)]; w = g[:, 0] > 0
    print(f"  real change {lo:3d}-{hi:<3d}: {g[w,2].mean():6.2f} / {g[~w,2].mean():6.2f}   {g[w,4].mean()/g[w,3].mean():5.2f} / {g[~w,4].mean()/g[~w,3].mean():5.2f}  ({w.sum()}, {(~w).sum()})")
W = json.load(open(T.DATA / "out/why.json"))
for n, sp in (("matched", .5), ("gentle", .2)):
    T.SPEED = sp; w = np.array([track(e, T.situation(e, r["seed"]))[:, 2].mean() > 0 for r in W[n]["rows"]]); ok = np.array([r["ok"] for r in W[n]["rows"]])
    print(f"{n}: reached with wall contact {ok[w].sum()}/{w.sum()}, without {ok[~w].sum()}/{(~w).sum()}")
