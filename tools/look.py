"""Does the model need better long guesses at all, or only to look more often?  No training: same weights, same scoring, same 50 moves, same 150 goals.
As shipped it looks at the start and after 25 moves, and plays the 25 moves in between without looking. Three ways to play:
  blind    as shipped: one plan of 25 moves per picture
  dream    plans again after every push (5 moves) for the moves left until 25, but from its own imagined code, without looking: the extra planning alone
  look     the same, but from the real picture after every push
Rule fixed before the first full run: look helps if look minus blind is above zero over the whole 95% range (drawing goals, average of the search seeds);
look minus dream says whether it is the looking and not the extra planning. Goals are played side by side, so the search draws other numbers than
try_lewm.py did; blind is therefore played again here. Looking after every push is what planners normally do, it is not a new idea.
  python look.py play HOME OUT.pt [SEEDS] [GOALS]      python look.py show OUT.pt..."""
import contextlib, io, sys, types
import numpy as np, torch
import topup as U
from cost import see
T = U.T; WAYS = ("blind", "dream", "look"); D = T.Path("data/out")

def solver(m, left, n, seed):
    s = T.CEMSolver(m, batch_size=n, num_samples=300, n_steps=30, topk=30, device="cuda", seed=seed)
    s.configure(action_space=T.gym.spaces.Box(-1, 1, (1, 2)), n_envs=n, config=types.SimpleNamespace(horizon=left, action_block=5)); return s

@torch.inference_mode()
def plan(m, z, goal, left, seed):
    """Best moves from the codes z (n x D) to the goal codes with `left` pushes to go, and the code imagined after the first push."""
    n = len(z); one = torch.zeros(n, 1, 1); info = {"pixels": one, "goal": one, "emb": z[:, None], "goal_emb": goal[:, None]}
    with contextlib.redirect_stdout(io.StringIO()): a = solver(m, left, n, seed).solve(info)["actions"].reshape(n, left, 10)
    nxt = m.rollout({"pixels": one[:, None].cuda(), "emb": z[:, None, None]}, a[:, None, :1].float().cuda())["predicted_emb"][:, 0, -1].float()
    return a.numpy().reshape(n, -1, 2) * T.STD + T.MEAN, nxt

def play(m, E, rows, way, seed):
    """Move at which each goal was won, or 0."""
    for e, r in zip(E, rows): e.reset(seed=int(r["seed"]), options={"state": r["start"]}); e._set_goal_state(r["goal"])
    won = np.zeros(len(rows), int); goal = see(m, [r["goal_pic"] for r in rows])
    for push in range(10):
        k = push % 5
        if k == 0 or way == "look": z = see(m, [T.pic(e) for e in E])
        if k == 0 or way != "blind": acts, z = plan(m, z, goal, 5 - k, seed * 100 + push); at = 0
        for a in range(at, at + 5):
            for i, e in enumerate(E):
                if not won[i] and e.step(acts[i, a])[2]: won[i] = push * 5 + a - at + 1
        at += 5
    return won

if __name__ == "__main__":
    if sys.argv[1] == "play":
        home, seeds, n = sys.argv[2], int((sys.argv + [2])[4]) if len(sys.argv) > 4 else 2, int(sys.argv[5]) if len(sys.argv) > 5 else 150
        rows = torch.load(D / "lost_original.pt", weights_only=False)["rows"][:n]; m = U.model(T.Path(home) / "hf_pusht"); won = {}
        E = [T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped for _ in range(min(50, n))]
        for s in range(seeds):
            for w in WAYS: won[w, s] = np.concatenate([play(m, E, rows[i:i+50], w, 1 + s * 10 + i // 50) for i in range(0, n, 50)]); print(home, w, s, "won", int((won[w, s] > 0).sum()), "of", n, flush=True)
        torch.save(dict(home=home, seeds=seeds, won=won, before=np.array([r["won"] is not None for r in rows])), sys.argv[3])
    else:
        rng = np.random.default_rng(0)
        for f in sys.argv[2:]:
            q = torch.load(f, weights_only=False); W = {w: np.stack([q["won"][w, s] for s in range(q["seeds"])]) for w in WAYS}; print(f"{q['home']}, goals won of {W['blind'].shape[1]}, one number per search seed")
            for w in WAYS: print(f"  {w:6s}{(W[w] > 0).sum(1).tolist()}   within the first 25 moves {((W[w] > 0) & (W[w] <= 25)).sum(1).tolist()}")
            for a, b in (("look", "blind"), ("look", "dream"), ("dream", "blind")): d = (W[a] > 0).mean(0) - (W[b] > 0).mean(0); lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), (2.5, 97.5)); print(f"  {a} minus {b}: {d.mean()*100:+.1f} points (95% {lo*100:+.1f} to {hi*100:+.1f})")
