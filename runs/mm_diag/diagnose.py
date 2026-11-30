import sys, json, torch
sys.path.insert(0,'.')
from cmos_mondeq.eval_convergence import _load
from cmos_mondeq.certificate import certificate
from bench.datasets import rmse_raw

def ev(path):
 ck,m,x,y,stats=_load(path,'val'); torch.set_num_threads(1)
 with torch.no_grad():
  u,_=m.equilibrium(x,1e-7,400); pred=m.predict_from_state(u,x); nominal=float(rmse_raw(pred,y,stats))
  w=m.matrix().clone(); g=m.gamma.clone(); vals={}
  # choose isolated perturbation reproducing original per-entry lognormal stream
  for mode in ('all','diag','offdiag','leak','U'):
   rows=[]
   for seed in range(20):
    m.clear_die(); m.set_die(seed,.10, .10 if mode=='leak' else 0)
    d=m._die.clone(); m.clear_die()
    if mode=='all': wt=w*d
    elif mode=='diag': wt=w*(torch.eye(m.n,device=w.device)*(d-1)+1)
    elif mode=='offdiag': wt=w*(1-torch.eye(m.n,device=w.device)+d*torch.eye(m.n,device=w.device))
    else: wt=w
    m._die=wt/w.clamp(min=1e-18) if False else torch.ones_like(w)
    if mode=='leak': m._leak_die=torch.exp(.10*torch.randn(m.n,generator=torch.Generator().manual_seed(seed),device=w.device,dtype=w.dtype))
    if mode in ('all','diag','offdiag'):
     # force actual W override via monkeypatched matrix
     m.matrix=lambda training_draw=False, wt=wt: wt
    if mode=='U':
     gen=torch.Generator().manual_seed(seed); du=torch.exp(.10*torch.randn(m.u.weight.shape,generator=gen,device=w.device)); m.u.weight.mul_(du)
    eq,info=m.equilibrium(x,1e-7,400); pp=m.predict_from_state(eq,x); rows.append(float(rmse_raw(pp,y,stats)))
    if mode=='U': m.u.weight.copy_(ck['model']['u.weight'])
    if mode in ('all','diag','offdiag'): del m.matrix
   vals[mode]={'mean':sum(rows)/20,'worst':max(rows)}
  j=(w*torch.diag(m.sigma_prime(u[0]))-torch.diag(g)); ji=torch.linalg.inv(j); vals['diag_W']={'mean_abs':float(w.diag().abs().mean()),'gamma_mean':float(g.mean()),'ratio_mean':float((w.diag().abs()/g).mean())}; vals['J_inv_fro']=float(torch.linalg.matrix_norm(ji).item()); vals['nominal_rmse']=nominal
 return vals
for margin in (.02,.2):
 path=f'runs/f2_sweep/lr1e-2_m{margin}_u_skipon.pt'; print(margin,json.dumps(ev(path)))
