"""Compare equilibrium solvers and ODE settling on a benchmark split."""
import argparse, json
import torch
from .model import CMOSMonDEQ


def _load(checkpoint, split):
    from bench.datasets import load
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    a = ck['args']; data = load(a['dataset'])
    x = data.get(f'x_{split}', data.get(f'X_{split}')).float()
    y = data[f'y_{split}'].float()
    model = CMOSMonDEQ(x.shape[-1], a.get('hidden', 32), y.shape[-1], margin=a.get('margin', .1),
        gamma0=a.get('gamma0', .5), alpha=a.get('alpha', .01), low_rank=a.get('rank'),
        quantize_w=a.get('quantize', False), mismatch_sigma=a.get('mismatch_sigma', 0.),
        output_compliance=a.get('compliance', False), readout=a.get('readout', 'u'),
        skip=a.get('skip', False), input_scale=a.get('input_scale', 1.))
    # Drop any die buffers saved mid mismatch-aware training (evaluate on a clean device).
    state = {k: v for k, v in ck['model'].items() if k not in ('_die', '_leak_die')}
    state['_die'] = torch.empty(0); state['_leak_die'] = torch.empty(0)
    model.load_state_dict(state); model.clear_die(); model.eval()
    return ck, model, x, y, data['stats']


def _anderson(model, x, beta, tol, max_iter, memory=5):
    """Independent per-example Anderson histories and residual tests."""
    b, n = x.shape[0], model.n
    v = x.new_zeros((b, n)); hist_x=[]; hist_r=[]; done=torch.zeros(b,dtype=torch.bool)
    its=torch.zeros(b,dtype=torch.long)
    for k in range(max_iter):
        r=model.field(v,x); res=r.norm(dim=1)/v.norm(dim=1).clamp_min(1.)
        newly=(res < tol) & ~done; its[newly]=k; done |= newly
        if bool(done.all()): break
        g=v+beta*r; hist_x.append(g); hist_r.append(r); hist_x=hist_x[-memory:]; hist_r=hist_r[-memory:]
        if len(hist_r)==1: cand=g
        else:
            R=torch.stack(hist_r,1); gram=R@R.transpose(1,2); gram=gram+(1e-6 if x.dtype==torch.float32 else 1e-12)*gram.diagonal(dim1=1,dim2=2).sum(-1).clamp_min(1e-30)[:,None,None]*torch.eye(len(hist_r),dtype=x.dtype)[None]
            rhs=torch.ones((b,len(hist_r),1),dtype=x.dtype)
            try:
                coeff=torch.linalg.solve(gram,rhs); den=coeff.sum(1,keepdim=True); den=torch.where(den.abs()<1e-20,torch.full_like(den,1e-20),den); coeff=coeff/den
                cand=(torch.stack(hist_x,1).transpose(1,2)@coeff).squeeze(-1)
            except RuntimeError as exc: raise
        v=torch.where(done[:,None],v,cand)
        its[~done]=k+1
    res=model.field(v,x).norm(dim=1)/v.norm(dim=1).clamp_min(1.)
    return v, {'n_iter':its, 'final_residual':res, 'cap_hit':res>=tol}


def _stats(vals, cap=None):
    t=torch.as_tensor(vals,dtype=torch.float64)
    return {'mean':float(t.mean()),'p95':float(torch.quantile(t,.95)),'max':float(t.max()),'cap_hits':int(cap.sum()) if cap is not None else 0}


@torch.no_grad()
def evaluate(checkpoint, split='val', max_iter=100, tol=1e-5, threads=1):
    torch.set_num_threads(threads)
    ck, model, x, y, stats = _load(checkpoint, split)
    L=float(model.gamma.max()+torch.linalg.matrix_norm(model.matrix(),2)*(1+model.alpha)); beta=1./max(L,1e-12)
    root, ni=model.equilibrium(x,tol=min(tol,1e-7),max_iter=max(200,max_iter*4))
    if bool(ni['cap_hit'].any()): raise RuntimeError('Newton failed to converge on evaluation split')
    pred_ref=model.predict_from_state(root, x)
    from .certificate import certificate
    with torch.enable_grad():
        pointwise_certificate=certificate(model, u=root, x=x)
    from .solver import fixed_point
    # own batched Euler with an honest cap
    def run_euler(anderson):
        v=x.new_zeros((len(x),model.n)); its=torch.zeros(len(x),dtype=torch.long); done=torch.zeros(len(x),dtype=torch.bool)
        hx=[]; hr=[]
        for k in range(max_iter):
            r=model.field(v,x); rel=r.norm(1) if False else r.norm(dim=1)/v.norm(dim=1).clamp_min(1.)
            new=(rel<tol)&~done; its[new]=k; done|=new
            if done.all(): break
            g=v+beta*r
            if not anderson: cand=g
            else:
                hx.append(g); hr.append(r); hx=hx[-5:]; hr=hr[-5:]
                if len(hr)<2: cand=g
                else:
                    R=torch.stack(hr,1); gram=R@R.transpose(1,2); gram=gram+(1e-6 if x.dtype==torch.float32 else 1e-12)*gram.diagonal(dim1=1,dim2=2).sum(-1).clamp_min(1e-30)[:,None,None]*torch.eye(len(hr),dtype=x.dtype)[None]
                    try:
                        c=torch.linalg.solve(gram,torch.ones(len(x),len(hr),1,dtype=x.dtype)); den=c.sum(1,keepdim=True); den=torch.where(den.abs()<1e-20,torch.full_like(den,1e-20),den); c=c/den
                        cand=(torch.stack(hx,1).transpose(1,2)@c).squeeze(-1)
                    except RuntimeError as exc: raise
            v=torch.where(done[:,None],v,cand); its[~done]=k+1
        res=model.field(v,x).norm(dim=1)/v.norm(dim=1).clamp_min(1.)
        return v, {'n_iter':its,'final_residual':res,'cap_hit':res>=tol}
    sols={}
    for name, is_and in [('anderson',True),('euler',False)]:
        sols[name]=run_euler(is_and)
    # Newton output itself provides iteration statistics.
    sols['newton']=(root,ni)
    solver_stats={}
    rmses={}
    from bench.datasets import rmse_raw
    for name,(u,info) in sols.items():
        dif=(model.predict_from_state(u, x)-pred_ref)
        rmses[name]={'normalized':float(dif.square().mean().sqrt()),'raw':float((dif*float(stats['y_std'])).square().mean().sqrt())}
        solver_stats[name]={**_stats(info['n_iter'],info['cap_hit']),'mean_residual':float(info['final_residual'].mean())}
    # ODE RK4 from zero plus five shared random starts per example, dimensionless t/tau.
    starts=[torch.zeros_like(root)]
    gen=torch.Generator().manual_seed(2718)
    for _ in range(5):
        direction=torch.randn(root.shape,generator=gen); direction=direction/direction.norm(dim=1,keepdim=True).clamp_min(1e-12)
        starts.append(direction*(10*torch.rand((len(x),1),generator=gen)))
    gamma_min=float(model.gamma.min()); dt=.05/gamma_min; max_time=100./gamma_min
    ode_times=[]; spreads=[]
    for initial in starts:
        u=initial.clone(); elapsed=torch.full((len(x),),float('nan'))
        steps=int(max_time/dt)
        for j in range(steps):
            d1=model.field(u,x); d2=model.field(u+dt*d1/2,x); d3=model.field(u+dt*d2/2,x); d4=model.field(u+dt*d3,x)
            u=u+dt*(d1+2*d2+2*d3+d4)/6
            err=(u-root).abs().amax(1); newly=torch.isnan(elapsed)&(err<1e-4)
            elapsed[newly]=(j+1)*dt*gamma_min
            if not torch.isnan(elapsed).any(): break
        ode_times.append(elapsed)
        spreads.append(u)
    ode=torch.cat(ode_times); finite=ode[torch.isfinite(ode)]
    stacked=torch.stack(spreads); spread=(stacked.max(0).values-stacked.min(0).values).abs().amax(1)
    return {'checkpoint':checkpoint,'split':split,'samples':len(x),'L':L,'beta':beta,'solvers':solver_stats,'output_rmse_vs_newton':rmses,
      'ode_tau_time':{'mean':float(finite.mean()) if finite.numel() else None,'p95':float(torch.quantile(finite,.95)) if finite.numel() else None,'max':float(finite.max()) if finite.numel() else None,'unsettled':int((~torch.isfinite(ode)).sum()),'starts_per_sample':len(starts)},
      'multistart_max_spread':float(spread.max()), 'newton_caps':int(ni['cap_hit'].sum()),
      'u_space_lambda_min_neg_symJ':{k:pointwise_certificate[k] for k in ('u_space_lambda_min_neg_symJ_min','u_space_lambda_min_neg_symJ_median','u_space_lambda_min_neg_symJ_mean','u_space_lambda_min_neg_symJ_fraction_negative')}}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--split',choices=['val','test'],default='val'); p.add_argument('--max-iter',type=int,default=100); p.add_argument('--tol',type=float,default=1e-5); p.add_argument('--threads',type=int,default=1)
    a=p.parse_args(); print(json.dumps(evaluate(a.checkpoint,a.split,a.max_iter,a.tol,a.threads),indent=2))
if __name__=='__main__': main()
