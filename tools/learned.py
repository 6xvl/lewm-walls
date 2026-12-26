"""How often does the model's own training data show a block turning at a wall?  Uses the exact published training file (galilai-group/lewm-pusht, MIT),
but only its positions, not the 14 GB of pictures. One step = 5 game steps, as in training; training cuts windows from every frame, so every frame that has
one 5 frames later in the same game counts as a step. Its split into 90% training and 10% checking is ignored.
Same rules as pressed.py: at a wall = a block corner within 1.5 px of it at some moment of the step; more than 5 px into a wall = a game glitch, kept apart.
"like our test" = block moved 15 to 40 px, as in the pushes the model guesses badly.
  python learned.py get       reads the positions from the web into data/expert/columns.npz (140 MB)
  python learned.py count     the training data, next to the practice scenes and test pushes of topup.py and pressed.py"""
import sys
import numpy as np
HOME = "data/"; FILE = HOME + "expert/columns.npz"; HOP = 5

def gap(S, L):
    """Smallest distance in px between the block's corners and a wall; S = states (x, y, block x, block y, angle)."""
    c, s = np.cos(S[:, 4:5]), np.sin(S[:, 4:5]); x, y = S[:, 2:3] + c * L[:, 0] - s * L[:, 1], S[:, 3:4] + s * L[:, 0] + c * L[:, 1]; return np.minimum(np.minimum(x.min(1), y.min(1)) - 7, 504 - np.maximum(x.max(1), y.max(1)))
def turned(a, b): return np.abs(np.degrees((b[:, 4] - a[:, 4] + np.pi) % (2 * np.pi) - np.pi))
def report(name, near, turn, shift, scene):
    """near = smallest gap during the step."""
    glitch = near < -5; wall, test = (near < 1.5) & ~glitch, (shift >= 15) & (shift < 40); n = len(near); f = lambda k: f"{k.sum():9,d} {k.mean():7.2%}"
    print(f"\n{name}: {n:,d} steps from {len(np.unique(scene)):,d} games")
    for what, k in (("at a wall", wall), ("at a wall, block moves 3 px or more", wall & (shift >= 3)), ("at a wall, turns over 5 degrees", wall & (turn > 5)), ("at a wall, turns over 15 degrees", wall & (turn > 15)), ("not at a wall, turns over 5 degrees", ~wall & ~glitch & (turn > 5)), ("through a wall (glitch)", glitch)): print(f"  {what:38s}{f(k)}   in {len(np.unique(scene[k])):,d} games")
    for what, k in (("at a wall", wall & test), ("not at a wall", ~wall & ~glitch & test)):
        if k.any(): print(f"  like our test, {what:23s}{f(k)}   average turn {turn[k].mean():.1f} degrees, over 5 degrees in {(turn[k] > 5).mean():.0%}")

if __name__ == "__main__":
    if sys.argv[1] == "get":
        import lance, os
        d = lance.dataset("hf://datasets/galilai-group/lewm-pusht/pusht_expert_train.lance"); t = d.to_table(columns=["episode_idx", "step_idx", "state"]); n = len(t); os.makedirs(HOME + "expert", exist_ok=True)
        np.savez(FILE, episode_idx=t["episode_idx"].to_numpy(), step_idx=t["step_idx"].to_numpy(), state=t["state"].combine_chunks().flatten().to_numpy().reshape(n, -1)); print(n, "frames")
    else:
        import torch, topup as U
        from see import FILES, pushes
        e = U.T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; e.reset(seed=0); L = np.array([p for sh in e.block.shapes for p in sh.get_vertices()]); e.reset(seed=3); assert abs(gap(e._get_obs()[None], L)[0] - U.gaps(e).min()) < 1e-6
        d = np.load(FILE); S, ep, st = d["state"].astype(np.float64), d["episode_idx"], d["step_idx"]; i = np.flatnonzero((ep[HOP:] == ep[:-HOP]) & (st[HOP:] == st[:-HOP] + HOP)); g = gap(S, L); near = np.min([g[i + k] for k in range(HOP + 1)], 0); a, b = S[i], S[i + HOP]
        print(f"{len(S):,d} frames, dot moves {np.linalg.norm(b[:, :2] - a[:, :2], axis=1).mean():.0f} px per step, block {np.linalg.norm(b[:, 2:4] - a[:, 2:4], axis=1).mean():.0f} px")
        report("THE MODEL'S TRAINING DATA", near, turned(a, b), np.linalg.norm(b[:, 2:4] - a[:, 2:4], axis=1), ep[i])
        for kind in ("wall", "open"):
            P, G = (np.concatenate([x(f) for f in FILES if f.name.startswith(kind)]) for x in (lambda f: torch.load(U.OUT / f"truth_{f.name}").double().numpy(), lambda f: torch.load(f)["gap"].numpy())); n, T = G.shape; a, b = P[:, :-1].reshape(n * T, -1), P[:, 1:].reshape(n * T, -1)
            report(f"OUR PRACTICE SCENES, {kind}", G.ravel(), turned(a, b), np.linalg.norm(b[:, 2:4] - a[:, 2:4], axis=1), np.repeat(np.arange(n), T))
        _, _, _, p0, p1, wall, seed, _ = pushes(); a, b = p0.cpu().double().numpy(), p1.cpu().double().numpy(); t = turned(a, b); print(f"\nOUR TEST PUSHES: at a wall {wall.sum()}, average turn {t[wall].mean():.1f} degrees, over 5 degrees in {(t[wall] > 5).mean():.0%}; far {(~wall).sum()}, {t[~wall].mean():.1f} degrees, {(t[~wall] > 5).mean():.0%}")
