"""Run the ready-made LeWorldModel on PushT without its 43 GB dataset.

The official test replays starts and goals from the training data. Here each one is new: random start,
clumsy player for 25 steps, final picture = goal. The model gets 50 steps to reach it from pictures only.
Planner and success rule are the library's own, with the paper's settings (CEM 300 x 30, top 30, horizon 5 x 5).
Action statistics are the published DINO-WM PushT ones; check() tests that they suit this model.
So the score is NOT directly comparable with the paper's 96%.

  python try_lewm.py --n 50 --speed 0.5 --name rough
"""
import argparse, json, os, time, types
from pathlib import Path
import cv2, gymnasium as gym, imageio, numpy as np, torch
import stable_worldmodel as swm
from stable_worldmodel.solver.cem import CEMSolver
from stable_worldmodel.wm.utils import load_pretrained

MEAN, STD = np.array([-0.0087, 0.0068]), np.array([0.2019, 0.2002])
PM, PS = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)
DATA = Path(os.environ.get("LEWM_HOME", "data"))      # another folder with hf_pusht/ and out/ = another model

def pic(e): return np.asarray(e.render()).copy()
def ready(frames): return torch.stack([(torch.from_numpy(f).permute(2, 0, 1) / 255. - PM) / PS for f in frames])
def moves(a): return ((a - MEAN) / STD).reshape(*a.shape[:-2], -1, 10)      # 5 game steps = 1 model step

SPEED = .5
def clumsy(e, rng):                                                         # slow random pushes around the block
    if rng.random() < .2 or not hasattr(e, "_aim"): e._aim = np.array(e.block.position) + rng.uniform(-90, 90, 2)
    return np.clip((np.clip(e._aim, 20, 490) - np.array(e.agent.position)) / 100 * SPEED + rng.normal(0, .05, 2), -.6, .6)

def situation(e, seed, steps=25):
    rng = np.random.default_rng(seed); e.reset(seed=int(seed)); e.__dict__.pop("_aim", None)
    for _ in range(30): e.step(clumsy(e, rng))
    s = e._get_obs(); e.reset(seed=int(seed), options={"state": s}); start, frames, acts = e._get_obs(), [pic(e)], []
    for _ in range(steps):
        a = clumsy(e, rng); e.step(a); frames.append(pic(e)); acts.append(a)
    return dict(seed=int(seed), s=s, goal=e._get_obs(), frames=frames, acts=np.array(acts), start=start,
                pushed=float(np.linalg.norm(e._get_obs()[2:4] - start[2:4])))

@torch.inference_mode()
def check(m, sits):
    """Does it predict? Error of the guessed next code, against 'nothing changes' and against wrong moves."""
    z = torch.stack([m.encode({"pixels": ready(s["frames"][::5])[None].cuda()})["emb"][0] for s in sits])   # N x 6 x D
    a = torch.from_numpy(np.stack([moves(s["acts"]) for s in sits])).float().cuda()
    def e(act): return (m.predict(z[:, :3], m.action_encoder(act[:, :3]))[:, -1] - z[:, 3]).pow(2).mean().item()
    still = (z[:, 2] - z[:, 3]).pow(2).mean().item()
    return {"right moves": e(a) / still, "moves from another game": e(a.roll(1, 0)) / still,
            **{f"moves scaled x{k}": e(a * k) / still for k in (.5, 2)}}

def play(e, s, plan=None, rng=None):
    e.reset(seed=s["seed"], options={"state": s["s"]}); e._set_goal_state(s["goal"]); film, ok = [pic(e)], False
    for t in range(50):
        if t % 25 == 0 and plan: acts = plan(film[-1], s["frames"][-1])
        a = acts[t % 25] if plan else (rng.normal(MEAN, STD) if rng else np.zeros(2))
        ok = e.step(a)[2]; film.append(pic(e))
        if ok: break
    return bool(ok), film

if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--n", type=int, default=50); q.add_argument("--seed", type=int, default=1000)
    q.add_argument("--speed", type=float, default=.5, help="player speed; .5 = rough"); q.add_argument("--name", default="run")
    q.add_argument("--push", type=float, default=20, help="keep only goals where the block moved at least this far")
    q.add_argument("--memory", type=int, default=0, help="correct guesses with this many past surprises, see remember.py")
    q.add_argument("--doubt", type=float, default=0, help="with --memory: avoid plans the memory doubts, 1 = as set by remember.py doubt"); q = q.parse_args(); SPEED = q.speed
    m = load_pretrained(str(DATA / "hf_pusht")).cuda().eval().requires_grad_(False)
    print(f"model: {sum(p.numel() for p in m.parameters())/1e6:.1f}M numbers on {torch.cuda.get_device_name(0)}", flush=True)
    e = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped
    sits, seed = [], q.seed
    while len(sits) < q.n:
        s = situation(e, seed); seed += 1
        if s["pushed"] >= q.push: sits.append(s)
    print(f"{q.n} new situations (from {seed - q.seed} tries), block moved {np.mean([s['pushed'] for s in sits]):.0f} px on average, move size {np.std([s['acts'] for s in sits]):.3f} (training data 0.20)", flush=True)
    c = check(m, sits); print("prediction error, 1.0 = assuming nothing moves:", {k: round(v, 3) for k, v in c.items()}, flush=True)
    if q.doubt and not q.memory: raise SystemExit("--doubt needs --memory")
    if q.memory:
        import remember, where; M = remember.ready(m, where.shape(e), q.memory).attach()
        if q.doubt: M.wary(q.doubt * torch.load(remember.DOUBT))
    solver = CEMSolver(m, batch_size=1, num_samples=300, n_steps=30, topk=30, device="cuda", seed=42)
    solver.configure(action_space=gym.spaces.Box(-1, 1, (1, 2)), n_envs=1, config=types.SimpleNamespace(horizon=5, action_block=5))
    took = []
    def plan(now, goal):
        t = time.time(); o = solver.solve({"pixels": ready([now])[None], "goal": ready([goal])[None], "action": torch.zeros(1, 1, 10)})
        took.append(time.time() - t); return o["actions"][0].reshape(25, 2).numpy() * STD + MEAN
    import io, contextlib
    res, films = [], []
    for i, s in enumerate(sits):
        with contextlib.redirect_stdout(io.StringIO()): ok, film = play(e, s, plan)
        res.append(dict(seed=s["seed"], pushed=s["pushed"], model=ok, random=play(e, s, rng=np.random.default_rng(i))[0], still=play(e, s)[0]))
        films.append((ok, film, s["frames"][-1]))
        if (i + 1) % 10 == 0: print(f"{i+1}: model {sum(r['model'] for r in res)}  random {sum(r['random'] for r in res)}  still {sum(r['still'] for r in res)}", flush=True)
    print(f"RESULT of {q.n}: model {sum(r['model'] for r in res)}, random moves {sum(r['random'] for r in res)}, doing nothing {sum(r['still'] for r in res)}; {np.mean(took):.1f}s per plan")
    json.dump(dict(check=c, results=res), open(DATA / f"out/{q.name}.json", "w"), indent=1)
    show = [f for f in films if f[0]][:3] + [f for f in films if not f[0]][:1]
    with imageio.get_writer(DATA / f"out/{q.name}.mp4", fps=10, macro_block_size=1) as w:
        for ok, film, goal in show:
            for k in range(len(film) + 10):
                f = np.concatenate([film[min(k, len(film) - 1)], goal], 1); f = cv2.resize(f, (896, 448), interpolation=cv2.INTER_NEAREST)
                f = np.concatenate([np.full((40, 896, 3), 25, np.uint8), f]); done = k >= len(film) - 1
                cv2.putText(f, "MODEL PLAYING" + ((" - REACHED" if ok else " - FAILED") if done else ""), (10, 28), 0, .8, (255, 255, 255), 2)
                cv2.putText(f, "GOAL PICTURE", (460, 28), 0, .8, (255, 255, 255), 2); w.append_data(f)
