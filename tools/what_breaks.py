"""What do goals that LeWorldModel imagines badly have in common?  Look at the 100 old goals, confirm on new ones.
AUC: chance that a badly imagined goal has more of the feature than a well imagined one. 0.5 = no link.
Rule fixed before running: a feature counts only if AUC >= 0.65 on the old goals and on the new ones, at both speeds.
"""
import argparse, json
import gymnasium as gym, numpy as np, torch
from scipy.stats import rankdata, spearmanr
import try_lewm as T
from why_fail import code, d, imagine

def track(e, s):
    """Replay the known moves and record what physically happens at every game step."""
    e.reset(seed=s["seed"], options={"state": s["s"]}); rows, prev = [], e._get_obs()
    for a in s["acts"]:
        e.step(a); o = e._get_obs(); turn = (o[4] - prev[4] + np.pi) % (2 * np.pi) - np.pi
        v = np.array([e.block.local_to_world(p) for sh in e.block.shapes for p in sh.get_vertices()])
        near = min(sh.point_query(tuple(e.agent.position)).distance for sh in e.block.shapes)
        rows.append([np.linalg.norm(o[2:4] - prev[2:4]), abs(np.degrees(turn)), float(v.min() < 10 or v.max() > 501), float(near < 17), np.linalg.norm(o[:2] - prev[:2])])
        prev = o
    return np.array(rows)                              # block move, turn, at wall, dot touching block, dot move

def features(t, s):
    hit = t[:, 3] > 0
    return {"block path": t[:, 0].sum(), "fastest block move": t[:, 0].max(), "total turning": t[:, 1].sum(), "fastest turn": t[:, 1].max(),
            "time block at wall": t[:, 2].mean(), "pushing while at wall": (t[:, 2] * t[:, 3]).mean(), "time touching": t[:, 3].mean(),
            "separate touches": (np.diff(np.r_[0, hit]) > 0).sum(), "dot speed": t[:, 4].mean(), "short start-to-goal": -s["scale"]}

def auc(x, y):
    y = np.asarray(y, bool); r = rankdata(x); return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())

def collect(m, e, seeds, speed, push=20):
    T.SPEED = speed; out = []
    for sd in seeds:
        s = T.situation(e, sd)
        if s["pushed"] < push: continue
        z = code(m, s["frames"][::5]); im = imagine(m, s["frames"][0], s["acts"]); s["scale"] = d(z[0], z[-1]).item(); t = track(e, s)
        with torch.inference_mode():                   # single 5-step guesses from real pictures, each tied to what happened then
            a = torch.from_numpy(T.moves(s["acts"])).float()[None].cuda()
            one = [d(m.predict(z[None, max(0, k-2):k+1], m.action_encoder(a[:, max(0, k-2):k+1]))[0, -1], z[k+1]).item() for k in range(5)]
        out.append(dict(raw=d(im[-1], z[-1]).item(), known=d(im[-1], z[-1]).item() / s["scale"], f=features(t, s),
                        one=one, still=[d(z[k], z[k+1]).item() for k in range(5)], ev=t.reshape(5, 5, 5)))
    return out

if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--new", type=int, default=230); q = q.parse_args()
    m = T.load_pretrained(str(T.DATA / "hf_pusht")).cuda().eval().requires_grad_(False)
    e = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; S = {}
    for name, sp in (("matched", .5), ("gentle", .2)):
        S["old " + name] = collect(m, e, [r["seed"] for r in json.load(open(T.DATA / f"out/{name}.json"))["results"]], sp)
        S["new " + name] = collect(m, e, range(5000, 5000 + q.new), sp)
    for k, v in S.items(): print(f"{k}: {len(v)} goals, badly imagined {sum(x['known'] >= .5 for x in v)}")
    print(f"{'AUC for badly imagined':24s}" + "".join(f"{k:>13s}" for k in S) + "   | link with raw error, new goals")
    new = S["new matched"] + S["new gentle"]
    for f in S["old matched"][0]["f"]:
        a = [auc([x["f"][f] for x in v], [x["known"] >= .5 for x in v]) for v in S.values()]
        print(f"{f:24s}" + "".join(f"{x:13.2f}" for x in a) + f"   | {spearmanr([x['f'][f] for x in new], [x['raw'] for x in new])[0]:+.2f}" + ("   PASSES" if min(a) >= .65 else ""))
    print("\nsingle 5-step guesses, new goals: what happened in those steps, error, real change, error/change")
    ev, one, still = (np.concatenate([np.asarray(x[k]) for x in new]) for k in ("ev", "one", "still"))
    mv, tu, wa, to = ev[:, :, 0].sum(1), ev[:, :, 1].sum(1), ev[:, :, 2].max(1) > 0, ev[:, :, 3].max(1) > 0
    for lab, g in (("dot moves, block still", (mv < 1) & (tu < 1)), ("pushed, little turning", (mv >= 1) & (tu < 10) & ~wa), ("pushed and turning >= 10", (tu >= 10) & ~wa),
                   ("at wall, little turning", (mv >= 1) & (tu < 10) & wa), ("at wall and turning >= 10", (tu >= 10) & wa)):
        print(f"  {lab:27s}{g.sum():5d}  {one[g].mean():7.2f} {still[g].mean():7.2f}  {one[g].sum()/still[g].sum():.2f}")
