"""How often does the block touch a wall in the original human PushT demonstrations (Diffusion Policy release)?
Some episodes START with the block overlapping a wall; those opening frames, until it first gets 5 px clear, are counted apart."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
import zarr, numpy as np, gymnasium as gym, try_lewm
r = zarr.open(sys.argv[1], mode="r"); S, ends = np.asarray(r["data/state"]), np.asarray(r["meta/episode_ends"])
e = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped; e.reset(seed=0)
L = np.array([p for sh in e.block.shapes for p in sh.get_vertices()]); c, s = np.cos(S[:, 4]), np.sin(S[:, 4])
V = np.stack([S[:, 2:3] + c[:, None]*L[:, 0] - s[:, None]*L[:, 1], S[:, 3:4] + s[:, None]*L[:, 0] + c[:, None]*L[:, 1]], -1)
gap = np.minimum(V.min(1) - 7, 504 - V.max(1)).min(1); mv = np.r_[np.linalg.norm(np.diff(S[:, 2:4], axis=0), axis=1), 0]; mv[ends - 1] = 0; go = mv > .5
eps = np.split(gap, ends[:-1]); opening = np.concatenate([np.cumsum(x >= 5) == 0 for x in eps]); print("moments in such openings:", opening.sum())
gap[opening] = np.nan; go &= ~opening; eps = np.split(gap, ends[:-1])
print(f"{len(ends)} demonstrations, {len(S)} moments; smallest gap {np.nanmin(gap):.1f} px, 1% {np.nanpercentile(gap,1):.1f}, middle {np.nanmedian(gap):.0f}")
for g in (1.5, 5, 30): print(f"  block within {g} px of a wall: {100*(gap[~opening]<g).mean():.2f}% of moments, {100*(gap[go]<g).mean():.2f}% of moments when it moves, in {sum((x<g).any() for x in eps)} demonstrations")
