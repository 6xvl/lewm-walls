"""Why does LeWorldModel miss goals: does it imagine wrong, or search badly?  Uses the goals of try_lewm.py.

For the first 25-step plan of each goal, distances in the model's own code space (start-to-goal = 1.0):
  known    imagined end of the moves that really made the goal (0 = perfect imagination)
  believed imagined end of the plan the model chose
  real     where that plan really ended
Labels fixed before running, for goals not reached:
  SEARCH  believed > known: better moves existed by its own measure and it missed them
  FOOLED  believed <= known and real > 2 x believed: it was sure, and wrong
  OTHER   anything else
"""
import argparse, contextlib, io, json, types
import gymnasium as gym, numpy as np, torch
import try_lewm as T

@torch.inference_mode()
def imagine(m, first, acts):                      # acts: 25 x 2 game moves -> 6 codes (start + 5)
    x = T.ready([first])[None, None].cuda(); a = torch.from_numpy(T.moves(acts)).float()[None, None].cuda()
    return m.rollout({"pixels": x, "action": torch.zeros(1, 1, 1, 10).cuda()}, a)["predicted_emb"][0, 0]

@torch.inference_mode()
def code(m, frames): return m.encode({"pixels": T.ready(frames)[None].cuda()})["emb"][0]
def d(a, b): return (a - b).pow(2).sum(-1)

if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--n", type=int, default=50); q = q.parse_args()
    m = T.load_pretrained(str(T.DATA / "hf_pusht")).cuda().eval().requires_grad_(False)
    e = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; out = {}
    for name, speed in (("matched", .5), ("gentle", .2)):
        T.SPEED = speed; rows, steps = [], []
        solver = T.CEMSolver(m, batch_size=1, num_samples=300, n_steps=30, topk=30, device="cuda", seed=42)
        solver.configure(action_space=gym.spaces.Box(-1, 1, (1, 2)), n_envs=1, config=types.SimpleNamespace(horizon=5, action_block=5))
        for r in json.load(open(T.DATA / f"out/{name}.json"))["results"][:q.n]:
            s = T.situation(e, r["seed"]); plans = []
            def plan(now, goal):
                o = solver.solve({"pixels": T.ready([now])[None], "goal": T.ready([goal])[None], "action": torch.zeros(1, 1, 10)})
                plans.append(o["actions"][0].reshape(25, 2).numpy() * T.STD + T.MEAN); return plans[-1]
            with contextlib.redirect_stdout(io.StringIO()): ok, _ = T.play(e, s, plan)
            z = code(m, s["frames"][::5]); goal, scale = z[-1], d(z[0], z[-1])
            true = imagine(m, s["frames"][0], s["acts"]); steps.append((d(true[1:], z[1:]) / d(z[:1], z[1:]).clamp(min=1e-6)).tolist())
            e.reset(seed=s["seed"], options={"state": s["s"]})                       # known moves again: do they still work?
            for a in s["acts"]: e.step(a)
            redo = bool(e.eval_state(s["goal"], e._get_obs())[0])
            e.reset(seed=s["seed"], options={"state": s["s"]})
            for a in plans[0]: e.step(a)
            o, g = e._get_obs(), s["goal"]; turn = abs(o[4] - g[4]); turn = min(turn, 2*np.pi - turn)
            k, b, w = (float(v / scale) for v in (d(true[-1], goal), d(imagine(m, s["frames"][0], plans[0])[-1], goal), d(code(m, [T.pic(e)])[0], goal)))
            rows.append(dict(seed=r["seed"], pushed=r["pushed"], ok=ok, redo=redo, known=k, believed=b, real=w, plan_size=float(np.std(plans[0])),
                             dot_off=float(np.linalg.norm(o[:2]-g[:2])), block_off=float(np.linalg.norm(o[2:4]-g[2:4])), turn_off=float(np.degrees(turn)),
                             label="reached" if ok else "SEARCH" if b > k else "FOOLED" if w > 2*b else "OTHER"))
        out[name] = dict(rows=rows, steps=steps); json.dump(out, open(T.DATA / "out/why.json", "w"), indent=1)
        print(f"== {name}: reached {sum(x['ok'] for x in rows)}/{len(rows)}, known moves still work {sum(x['redo'] for x in rows)}")
        print("  imagination error with the true moves, after 5,10,15,20,25 steps (1.0 = nothing moves):", np.median(steps, 0).round(2).tolist())
        for lab in ("reached", "SEARCH", "FOOLED", "OTHER"):
            g = [x for x in rows if x["label"] == lab]
            if g: print(f"  {lab:8s}{len(g):3d} | median " + "  ".join(f"{k} {np.median([x[k] for x in g]):.2f}" for k in ("known", "believed", "real", "dot_off", "block_off", "turn_off", "plan_size")), flush=True)
