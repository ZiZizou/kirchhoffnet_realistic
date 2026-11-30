"""Compare Newton, Euler/Anderson, and monotone splitting solvers."""
import argparse, json
import torch
from .eval_convergence import _load, _anderson, _stats
from .splitting import solve

@torch.no_grad()
def evaluate(checkpoint,split='val',tol=1e-5,max_iter=100):
    _,model,x,_,_=_load(checkpoint,split); x=x.float(); model.eval()
    root,ni=model.equilibrium(x,tol=min(tol,1e-7),max_iter=max(200,max_iter*4))
    if ni['cap_hits']: raise RuntimeError('Newton failed')
    W=model.matrix(); L=float(model.gamma.max()+torch.linalg.matrix_norm(W,2)*(1+model.alpha)); out={}
    for beta in (1/L,2/L,1.):
        u,info=_anderson(model,x,beta,tol,max_iter)
        out[f'Anderson-Euler beta={beta:.5g}']={'stats':_stats(info['n_iter'],info['cap_hit']),'diverged':bool((~torch.isfinite(u)).any()),'max_abs_u_err':float((u-root).abs().max())}
    out['Newton']={'stats':_stats(ni['n_iter'],ni['cap_hit']),'max_abs_u_err':0.}
    # η sweep, choose smallest mean residual among methods that converge, favor few iterations.
    m=float(model.margin); LB=float(torch.linalg.matrix_norm(torch.diag(model.gamma)-W,2)); center=1/max((m*LB)**.5,1e-8)
    for method in ('dr','pr'):
        candidates=[]
        for eta in (center*.25,center*.5,center,center*2,center*4):
            u,info=solve(model,x,eta,method,tol,max_iter)
            candidates.append((int(info['cap_hit'].sum()),float(info['n_iter'].float().mean()),eta,u,info))
        caps,mean,eta,u,info=min(candidates,key=lambda q:(q[0],q[1]))
        out[method.upper()+f' eta={eta:.5g}']={'stats':_stats(info['n_iter'],info['cap_hit']),'max_abs_u_err':float((u-root).abs().max())}
        if method=='dr':
            u,info=solve(model,x,eta,method,tol,max_iter,True)
            out['Anderson-DR']={'stats':_stats(info['n_iter'],info['cap_hit']),'max_abs_u_err':float((u-root).abs().max())}
    return {'checkpoint':checkpoint,'samples':len(x),'L':L,'solvers':out}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--split',default='val',choices=['val','test']); p.add_argument('--tol',type=float,default=1e-5); p.add_argument('--max-iter',type=int,default=100); a=p.parse_args(); print(json.dumps(evaluate(a.checkpoint,a.split,a.tol,a.max_iter),indent=2))
if __name__=='__main__': main()
