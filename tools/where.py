"""Reads block and dot positions, in pixels, out of LeWorldModel's codes, so guesses can be scored in pixels everywhere on the board.
Learned from true pictures of real play only, never from the model's guesses. Seeds are not used by any test.
  python where.py collect FIRST_SEED N    codes and true positions from new play, half started at walls
  python where.py fit                     fits on all collected files but the last, prints the error on the last one by place
"""
import sys
import numpy as np, torch
import try_lewm as T
FILE = T.Path("data/topup/reader.pt")
def net(): return torch.nn.Sequential(torch.nn.Linear(192, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 6))
def target(P): return torch.stack([(P[..., 0]-256)/128, (P[..., 1]-256)/128, (P[..., 2]-256)/128, (P[..., 3]-256)/128, P[..., 4].cos(), P[..., 4].sin()], -1)
def reader(): r = net(); r.load_state_dict(torch.load(FILE)); return r.cuda().eval().requires_grad_(False)
def corners(y, L):
    """Block corners in px from six numbers (dot xy, block xy, cos, sin); L = corners in the block's own frame."""
    c, s = torch.nn.functional.normalize(y[..., 4:6], dim=-1).unbind(-1); x, z = L[:, 0], L[:, 1]
    return torch.stack([y[..., 2:3]*128+256 + c[..., None]*x - s[..., None]*z, y[..., 3:4]*128+256 + s[..., None]*x + c[..., None]*z], -1)
def shape(e): return torch.tensor(np.array([p for sh in e.block.shapes for p in sh.get_vertices()]), dtype=torch.float32).cuda()

if __name__ == "__main__":
    import topup as U
    e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; e.reset(seed=0); L = shape(e)
    if sys.argv[1] == "collect":
        from why_fail import code
        m, first, n, Z, P, G = U.model(), int(sys.argv[2]), int(sys.argv[3]), [], [], []
        for sd in range(first, first + n):
            rng = np.random.default_rng(sd); T.SPEED = rng.choice([.2, .5]); U.start(e, rng, sd % 2 == 0); e.__dict__.pop("_aim", None); pics = []
            for t in range(50):
                e.step(T.clumsy(e, rng))
                if t % 4 == 3: pics.append(T.pic(e)); P.append(e._get_obs()[:5]); G.append(U.gaps(e))
            Z.append(code(m, pics).cpu())
        torch.save({"z": torch.cat(Z), "p": torch.tensor(np.array(P), dtype=torch.float32), "g": torch.tensor(np.array(G))}, U.OUT / f"play_{first}.pt")
    else:
        D = [torch.load(f) for f in sorted(U.OUT.glob("play_*.pt"))]; Z, P = (torch.cat([d[k] for d in D[:-1]]).cuda() for k in "zp"); torch.manual_seed(0)
        r = net().cuda(); opt = torch.optim.AdamW(r.parameters(), 1e-3, weight_decay=1e-2); steps = 8000; S = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            j = torch.randint(len(Z), (512,), device="cuda"); loss = (r(Z[j] + .05*torch.randn_like(Z[j])) - target(P[j])).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step(); S.step()
        torch.save(r.state_dict(), FILE); t = D[-1]; r.requires_grad_(False)
        err = (corners(r(t["z"].cuda()), L) - corners(target(t["p"].cuda()), L)).norm(dim=-1).mean(-1).cpu().numpy(); g = np.sort(t["g"].numpy(), 1)
        print(f"fitted on {len(Z)} pictures")
        for lab, k in (("far (>60 px)", g[:, 0] > 60), ("touching one wall", (g[:, 0] < 1.5) & (g[:, 1] >= 1.5)), ("corner, two walls", g[:, 1] < 1.5)):
            print(f"reader error, unseen play, {lab}: {np.median(err[k]):.1f} px (middle), {err[k].mean():.1f} (average), {k.sum()} pictures, deepest into wall {g[k, 0].min():.0f} px")
