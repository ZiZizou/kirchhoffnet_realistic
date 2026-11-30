"""Equilibrium solvers adapted from deqnet/src/utils/deq_solver.py (commit 897c30a).
Original fixed-point/Anderson routines by the deqnet authors; adaptation adds residual
restart, safe fallback and Winston--Kolter forward-backward splitting.
"""
from typing import Callable
import torch

@torch.no_grad()
def fixed_point(f: Callable, v0: torch.Tensor, beta=0.1, tol=1e-6, max_iter=1000):
    v=v0.clone(); residual=float('inf')
    for i in range(max_iter):
        r=f(v); residual=r.abs().max().item()
        if not torch.isfinite(r).all(): break
        if residual <= tol: return v, dict(n_iter=i, final_residual=residual, converged=True, cap_hit=False)
        v=v+beta*r
    return v, dict(n_iter=max_iter, final_residual=residual, converged=False, cap_hit=True)

@torch.no_grad()
def anderson(f, v0, m=5, beta=1., tol=1e-6, max_iter=100, growth_limit=1.5):
    """Anderson acceleration with growth restart and fixed-point fallback."""
    v=v0.clone(); histx=[]; histr=[]; best=v.clone(); bestres=float('inf'); growth=0; restarted=0
    for k in range(max_iter):
        r=f(v); res=r.abs().max().item()
        if not torch.isfinite(r).all(): break
        if res<bestres: bestres=res; best=v.clone()
        if res<=tol: return v,dict(n_iter=k,final_residual=res,converged=True,cap_hit=False,restarts=restarted)
        growth = growth+1 if res > growth_limit*bestres else 0
        if growth>=2:
            histx.clear(); histr.clear(); growth=0; restarted+=1
            v=v0.clone() if restarted==1 else best.clone()
            continue
        g=v+beta*r; histx.append(g.reshape(-1)); histr.append(r.reshape(-1)); histx=histx[-m:]; histr=histr[-m:]
        if len(histr)>1:
            fs=torch.stack(histr,1); gram=fs.T@fs+1e-8*torch.eye(len(histr),device=v.device,dtype=v.dtype)
            ones=torch.ones(len(histr),device=v.device,dtype=v.dtype)
            try:
                a=torch.linalg.solve(gram,ones); a=a/a.sum()
                v=(torch.stack(histx,1)@a).view_as(v)
            except RuntimeError: v=g
        else: v=g
    # deterministic robust fallback with small Euler step from best iterate
    vf,info=fixed_point(f,best,beta=min(beta,0.05),tol=tol,max_iter=max_iter*4)
    info.update(cap_hit=not info['converged'],restarts=restarted,anderson_cap=True)
    return vf,info

@torch.no_grad()
def forward_backward(W, sigma, drive, gamma, z0, tol=1e-7, max_iter=2000):
    """Solve 0 in Γσ⁻¹(z)-Wz-drive by relaxed proximal-gradient splitting.
    Uses z-step z <- σ((Wz+drive)/Γ); contraction is guaranteed by model certificate.
    """
    z=z0.clone()
    for k in range(max_iter):
        zn=sigma((z@W.T+drive)/gamma)
        r=(zn-z).abs().max().item()
        if r<=tol: return zn,dict(n_iter=k+1,final_residual=r,converged=True,cap_hit=False)
        z=0.5*z+0.5*zn
    return z,dict(n_iter=max_iter,final_residual=r,converged=False,cap_hit=True)
