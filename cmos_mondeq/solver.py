"""Batched independent Anderson: histories, coefficients, residual tests per sample."""
import torch
@torch.no_grad()
def anderson(f,v0,m=5,beta=.1,tol=1e-6,max_iter=200,growth_limit=1.5):
    v=v0.clone(); B=v.reshape(-1,v.shape[-1]).shape[0]; shape=v.shape; flat=lambda q:q.reshape(B,-1)
    hx=[]; hr=[]; best=v.clone(); bestres=torch.full((B,),float('inf'),device=v.device,dtype=v.dtype); its=torch.zeros(B,dtype=torch.long,device=v.device); restarts=torch.zeros_like(its); growth=torch.zeros_like(its); done=torch.zeros(B,dtype=torch.bool,device=v.device)
    for k in range(max_iter):
        r=f(v); rf=flat(r); vf=flat(v); res=rf.norm(dim=1)/vf.norm(dim=1).clamp_min(1.); finite=torch.isfinite(rf).all(dim=1); done|=(res<=tol)|~finite
        improve=res<bestres; bestres=torch.where(improve,res,bestres); best=torch.where(improve.reshape((-1,)+(1,)*(v.ndim-1)),v,best); its=torch.where(~done,torch.full_like(its,k+1),its)
        if done.all(): break
        growth=torch.where((res>growth_limit*bestres)&~done,growth+1,torch.zeros_like(growth)); restart=(growth>=2)&~done
        if restart.any():
            restarts+=restart.long(); growth=torch.where(restart,torch.zeros_like(growth),growth); v=torch.where(restart.reshape((-1,)+(1,)*(v.ndim-1)),best,v)
        g=v+beta*r; hx.append(flat(g)); hr.append(rf); hx=hx[-m:]; hr=hr[-m:]
        if len(hr)>1:
            R=torch.stack(hr,dim=1); gram=R@R.transpose(1,2)+1e-8*torch.eye(len(hr),device=v.device,dtype=v.dtype)[None]
            ones=torch.ones(B,len(hr),1,device=v.device,dtype=v.dtype)
            try:
                coeff=torch.linalg.solve(gram,ones); coeff=coeff/coeff.sum(dim=1,keepdim=True).clamp_min(1e-20); cand=(torch.stack(hx,dim=1)@coeff).squeeze(-1).reshape_as(v)
            except RuntimeError: cand=g
        else:cand=g
        v=torch.where(done.reshape((-1,)+(1,)*(v.ndim-1)),v,cand)
    # Per-sample safeguarded damped fixed-point fallback for samples not converged.
    residuals=[]
    for j in range(1000):
        r=f(v); res=flat(r).norm(dim=1)/flat(v).norm(dim=1).clamp_min(1.); pending=(res>tol)&torch.isfinite(res)
        if not pending.any(): break
        v=torch.where(pending.reshape((-1,)+(1,)*(v.ndim-1)),v+min(beta,.01)*r,v); its+=pending.long()
    r=f(v); rr=flat(r).norm(dim=1)/flat(v).norm(dim=1).clamp_min(1.)
    cap=rr>tol; info={'n_iter':its,'final_residual':rr,'converged':~cap,'cap_hit':cap,'restarts':restarts}
    info.update(mean_iter=float(its.float().mean()),max_iter=int(its.max()),cap_hits=int(cap.sum()),max_residual=float(rr.max()))
    return v,info
@torch.no_grad()
def fixed_point(f,v0,beta=.01,tol=1e-6,max_iter=1000):
    v=v0.clone()
    for i in range(max_iter):
        r=f(v); v=v+beta*r; rel=(r.norm(dim=-1)/v.norm(dim=-1).clamp_min(1)).max().item()
        if rel<=tol:return v,{'n_iter':i+1,'final_residual':rel,'converged':True,'cap_hit':False}
    return v,{'n_iter':max_iter,'final_residual':rel,'converged':False,'cap_hit':True}
