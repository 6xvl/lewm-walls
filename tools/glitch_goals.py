"""Do the missed goals come from clean wall contact or from the block being shoved through a wall (over 5 px, a game glitch)?"""
import json
import numpy as np, try_lewm as T, topup as U
e = T.gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped
for name, sp in (("matched", .5), ("gentle", .2)):
    T.SPEED = sp; C = {"no wall": [], "clean wall contact": [], "through the wall": []}
    for r in json.load(open(T.DATA / f"out/{name}.json"))["results"]:
        s = T.situation(e, r["seed"]); e.reset(seed=r["seed"], options={"state": s["s"]}); g = [U.gaps(e).min()]
        for a in s["acts"]: e.step(a); g.append(U.gaps(e).min())
        C["through the wall" if min(g) < -5 else "clean wall contact" if min(g) < 1.5 else "no wall"].append(r["model"])
    print(name, "goals reached:", {k: f"{sum(v)} of {len(v)}" for k, v in C.items()})
