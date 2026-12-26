"""Silences whole groups on the pushes of heads.py: all heads, the MLP of each layer, the older pictures, and the move. Runs heads.py first.
  python blocks.py"""
import sys,io,contextlib,runpy,numpy as np,torch
for name in ("original","average"):
    sys.argv=["heads.py",f"data/topup/heads/{name}"]
    with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path("heads.py")
    B,A,error,b0,m,span,U=(g[k] for k in ("B","A","error","b0","m","span","U")); L=m.predictor.transformer.layers
    say=lambda n,e:print(f"  {n:34s} wall {span(e-b0,B[1],B[2])}   far {span(e-b0,B[1],~B[2])}",flush=True)
    print(name); say("all 96 heads silenced",error(B,g["heads"]))
    for l in range(6): say(f"16 heads of layer {l}",error(B,[(l,h) for h in range(16)]))
    # the other block of each layer: its output replaced by its average over the first scene set
    seen={}; on=set(); 
    def mk(l):
        def go(_,a,o):
            k=(l,o.shape[1])
            if k in on_learn: seen.setdefault(k,o.mean(0,keepdim=True)); return
            if l in on: return seen[k].expand_as(o)
        return go
    on_learn={(l,t) for l in range(6) for t in (1,2,3)}; hs=[x.mlp.register_forward_hook(mk(l)) for l,x in enumerate(L)]; error(A); on_learn=set()
    for l in range(6): on.clear(); on.add(l); say(f"thinking block (MLP) of layer {l}",error(B))
    on.clear(); on.update(range(6)); say("all 6 MLPs",error(B)); on.clear(); [h.remove() for h in hs]
    P,s,w,o,Lc=B; one=[(i,z[:,-1:],a[:,-1:],p) for i,z,a,p in P]; say("only the newest picture shown",error((one,s,w,o,Lc)))
    ae=m.action_encoder; f=ae.forward; mean={}
    def flat(a): y=f(a); return y.mean(0,keepdim=True).expand_as(y)
    ae.forward=flat; say("move hidden (average move)",error(B)); ae.forward=f
