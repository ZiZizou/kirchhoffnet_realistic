#!/usr/bin/env python3
"""Batched continuous-time tracking check (Theorem 2), float64 RK4."""
import os,sys,json,math,time,glob,copy
sys.path.insert(0,os.path.abspath(os.path.join(os.path.dirname(__file__),'../..')))
import torch,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cmos_mondeq.model import CMOSMonDEQ
from cmos_mondeq.eval_convergence import _load
torch.set_num_threads(16); torch.set_default_dtype(torch.float64)
A=.01; OUT='runs/theory'
MARGIN_W=.0158  # omega*tau used for the margin-slope fit (closest grid point to .01)
MULTI_P=(.31,1.17,2.09)
def log(*a): print(*a,flush=True)
def getp(m):
 W=m.matrix().detach(); g=m.gamma.detach(); U=(m.u.weight*(m._u_die if m._u_die is not None else 1.)).detach()*m.input_scale; b=m.u.bias.detach()+m.bias.detach()+(m._offset_die if m._offset_die is not None else 0.); return W,g,U,b
def sig(u): return torch.tanh(.99*u)+.01*u
def sp(u): return .99/torch.cosh(.99*u).square()+.01
def field(u,x,W,g,U,b): return -g*u+torch.bmm(W,sig(u).unsqueeze(-1)).squeeze(-1)+torch.bmm(U,x.unsqueeze(-1)).squeeze(-1)+b
def drive_batch(t,x0,amp,v,w,multi):
 # x0,v: (B,din); amp,multi: (B,) float64 (multi=1 selects the three-tone drive).
 s1=math.sin(w*t); d1=w*math.cos(w*t)
 s3=sum(math.sin((j+1)*w*t+MULTI_P[j])/(j+1) for j in range(3))/math.sqrt(1.75)
 d3=w*sum(math.cos((j+1)*w*t+MULTI_P[j]) for j in range(3))/math.sqrt(1.75)
 s=(1-multi)*s1+multi*s3; ds=(1-multi)*d1+multi*d3
 return x0+(amp*s)[:,None]*v, (amp*ds)[:,None]*v
def newton(x,W,g,U,b,u=None):
 B,n=x.shape[0],W.shape[1]; u=torch.zeros(B,n) if u is None else u.clone()
 for _ in range(100):
  f=field(u,x,W,g,U,b); J=W*sp(u)[:,None,:]-torch.diag_embed(g.expand(B,-1)); step=torch.linalg.solve(J,-f.unsqueeze(-1)).squeeze(-1); old=f.norm(dim=1); scale=torch.ones(B); cand=u+step
  for _ in range(12):
   bad=field(cand,x,W,g,U,b).norm(dim=1)>old
   if not bad.any(): break
   scale=torch.where(bad,scale*.5,scale); cand=u+scale[:,None]*step
  u=cand
  if field(u,x,W,g,U,b).norm(dim=1).max()<1e-10: break
 return u,field(u,x,W,g,U,b).norm(dim=1)
def random_model(m,rng):
 q=CMOSMonDEQ(8,32,1,margin=m,gamma0=1.,alpha=.01).double()
 with torch.no_grad():
  q.a.copy_(.5/math.sqrt(32)*torch.randn(q.a.shape,generator=rng)); q.s.copy_(.5/math.sqrt(32)*torch.randn(q.s.shape,generator=rng)); q.gamma_raw.fill_(math.log(math.expm1(1.))); q.u.weight.copy_(torch.randn(q.u.weight.shape,generator=rng)/math.sqrt(8)); q.u.bias.zero_(); q.bias.zero_()
 return q.eval()
def run():
 t0=time.time(); torch.manual_seed(212); rng=torch.Generator().manual_seed(717)
 # ~8 log-spaced omega*tau values covering [0.003, 1].
 omegas=[.003,.0069,.0158,.0362,.083,.19,.436,1.]
 cases=[]; skipped=[]
 def add(label,m,sigma,di,model,x0,amp):
  if sigma: model.set_die((9300 if label.startswith('random') else 18200)+di,sigma,components='W,leak,U')
  W,g,U,b=getp(model); mu=float(torch.linalg.eigvalsh(torch.diag(g)-(W+W.T)/2).min())
  if mu<=0: skipped.append(dict(model=label,die=di,sigma=sigma,mu=mu)); return
  v=torch.randn(model.input_dim,generator=torch.Generator().manual_seed(704+di)); v/=v.norm()
  for multi in [False,True]:
   for w in omegas: cases.append(dict(model=label,margin=float(m),sigma=sigma,die=di,kind='multi' if multi else 'single',w=w,x0=x0.clone(),amp=amp,v=v.clone(),W=W.clone(),g=g.clone(),U=U.clone(),b=b.clone(),mu=mu,Un=float(torch.linalg.matrix_norm(U,2))))
 for m in [.02,.05,.1,.2,.35]:
  base=random_model(m,rng)
  # nominal die once, plus three mismatched dies (3 dies per model + nominal).
  model=random_model(m,rng); model.load_state_dict(base.state_dict()); add(f'random_m{m:g}_nominal',m,0.,0,model,torch.zeros(8),.5)
  for di in range(3):
   model=random_model(m,rng); model.load_state_dict(base.state_dict()); add(f'random_m{m:g}_die{di}',m,.116,di,model,torch.zeros(8),.5)
 for ckpt in sorted(glob.glob('runs/allmm/*.pt')):
  _,base,x,_,_=_load(ckpt,'train'); x=x.double(); amp=float((x.max(0).values-x.min(0).values).norm()/2)
  for sigm in [.069,.116]:
   for di in range(3):
    model=copy.deepcopy(base); add(os.path.basename(ckpt),base.margin,sigm,di,model,x.mean(0),amp)
 log(f'cases={len(cases)} skipped={len(skipped)} setup={time.time()-t0:.1f}s')
 # Algebra equivalence assertion against model.field in float64.
 check=random_model(.1,rng); W,g,U,b=getp(check); q=torch.randn(3,32); x=torch.randn(3,8); assert (field(q,x,W.expand(3,-1,-1),g,U.expand(3,-1,-1),b.expand(3,-1))-check.field(q,x)).abs().max()<1e-10
 log('algebra assertion ok')
 records=[]
 for w in omegas:
  group=[c for c in cases if c['w']==w]
  dims=sorted(set((c['W'].shape[0],c['x0'].numel()) for c in group))
  for n,din in dims:
   sub=[c for c in group if c['W'].shape[0]==n and c['x0'].numel()==din]; B=len(sub)
   W=torch.stack([c['W'] for c in sub]); g=torch.stack([c['g'] for c in sub]); U=torch.stack([c['U'] for c in sub]); b=torch.stack([c['b'] for c in sub])
   x0=torch.stack([c['x0'] for c in sub]); v=torch.stack([c['v'] for c in sub]); amp=torch.tensor([c['amp'] for c in sub]); multi=torch.tensor([float(c['kind']=='multi') for c in sub])
   dt=min(.05/float(g.max()),.02/(3*w)); transient=max(20.,2*math.pi/w); duration=4*math.pi/w; steps=math.ceil((transient+duration)/dt); dt=(transient+duration)/steps; period=2*math.pi/w; stride=max(1,round(period/100/dt))
   def xs(t): return drive_batch(t,x0,amp,v,w,multi)
   log(f'omega_tau={w} n={n} din={din} B={B} steps={steps} dt={dt:.4g} stride={stride} t0={time.time()-t0:.0f}s')
   ts=time.time()
   with torch.no_grad():
    u,_=newton(xs(0.)[0],W,g,U,b); samples=[]; floor=0.; drift=[]; prev=None; pt=None
    for k in range(steps):
     t=k*dt; x_t=xs(t)[0]; a=field(u,x_t,W,g,U,b); x_h=xs(t+dt/2)[0]; bb=field(u+dt*a/2,x_h,W,g,U,b); cc=field(u+dt*bb/2,x_h,W,g,U,b); x_e=xs(t+dt)[0]; dd=field(u+dt*cc,x_e,W,g,U,b); u=u+dt*(a+2*bb+2*cc+dd)/6; tt=(k+1)*dt
     if tt<transient or tt>transient+duration or k%stride: continue
     x_s,xd_s=xs(tt); eq,res=newton(x_s,W,g,U,b,samples[-1][0] if samples else None); floor=max(floor,float(res.max())); z=sig(u); ze=sig(eq); err=(z-ze).norm(dim=1); J=W*sp(eq)[:,None,:]-torch.diag_embed(g.expand(B,-1)); udot=-torch.linalg.solve(J,torch.bmm(U,xd_s.unsqueeze(-1)).squeeze(-1).unsqueeze(-1)).squeeze(-1); lin=(sp(eq)*torch.linalg.solve(J,udot)).norm(dim=1); samples.append((eq,err,lin,xd_s.norm(dim=1),tt))
     if prev is not None: drift.append((ze-prev).norm(dim=1)/(tt-pt))
     prev=ze; pt=tt
   log(f'  integrated {len(samples)} samples in {time.time()-ts:.1f}s')
   for i,c in enumerate(sub):
    es=torch.stack([s[1][i] for s in samples]); ls=torch.stack([s[2][i] for s in samples]); rate=float(torch.stack([s[3][i] for s in samples]).max()); dm=float(torch.minimum(sp(u[i]).min(),sp(samples[-1][0][i]).min())); c.update(omega_tau=w,dt=dt,steps=steps,samples=len(samples),sup_xdot=rate,sup_error=float(es.max()),rms_error=float(es.square().mean().sqrt()),linearized_sup=float(ls.max()),local_bound=c['Un']*rate/(dm*dm*c['mu']**2),global_bound=c['Un']*rate/(A*A*c['mu']**2),d_min=dm,newton_floor=floor,min_error=float(es.min()),floor_ratio=float(es.min()/max(floor,1e-300)),drift_check=float(torch.stack(drift)[:,i].max()*c['mu']/(c['Un']*rate+1e-30)) if drift else None)
    records.append({k:v for k,v in c.items() if not torch.is_tensor(v)})
  with open(OUT+'/verify_tracking_bound.partial.json','w') as f: json.dump(dict(partial=True,omegas_done=omegas[:omegas.index(w)+1],results=records),f)
  log(f'omega_tau={w} done, {len(records)} records so far, t={time.time()-t0:.0f}s')
 def ratios(a,b):
  z=[r[a]/max(r[b],1e-300) for r in records if r.get(a,0)>0 and r.get(b,0)>0]; return dict(median=float(np.median(z)),min=float(min(z)),max=float(max(z))) if z else None
 slopes=[]
 for name in sorted(set(r['model'] for r in records)):
  rr=[r for r in records if r['model']==name and r['omega_tau']<=.05 and r['sup_error']>0]
  if len(rr)>1: slopes.append(dict(model=name,slope=float(np.polyfit(np.log([r['sup_xdot'] for r in rr]),np.log([r['sup_error'] for r in rr]),1)[0]),n=len(rr)))
 margins=[]
 for m in [.02,.05,.1,.2,.35]:
  rr=[r for r in records if r['model'].startswith('random') and r['margin']==m and r['omega_tau']==MARGIN_W and r['sup_error']>0]
  if len(rr)>1: margins.append(dict(margin=m,slope=float(np.polyfit(np.log([r['mu'] for r in rr]),np.log([r['sup_error'] for r in rr]),1)[0]),n=len(rr)))
 summary=dict(cases=len(records),skipped_nonpositive=len(skipped),slew_slopes=slopes,margin_slopes=margins,ratios={'empirical_over_linearized':ratios('sup_error','linearized_sup'),'local_bound_over_empirical':ratios('local_bound','sup_error'),'global_bound_over_empirical':ratios('global_bound','sup_error')},max_floor_ratio=max(r['floor_ratio'] for r in records),min_floor_ratio=min(r['floor_ratio'] for r in records),max_drift_check=max(r['drift_check'] or 0 for r in records),runtime_seconds=time.time()-t0)
 reductions=['omega_tau grid: 8 log-spaced values in [0.003,1]','transient max(20, one period), measurement window two periods','random models: nominal die plus three mismatched dies per margin','checkpoint dies: three per sigma','stride: 100 samples per period']
 with open(OUT+'/verify_tracking_bound.json','w') as f: json.dump(dict(results=records,summary=summary,frequency_grid_omega_tau=omegas,skipped=skipped,scope_reductions=reductions),f,indent=2)
 fig,ax=plt.subplots(1,2,figsize=(12,5)); colors=plt.cm.viridis(np.linspace(0,1,5))
 for j,m in enumerate([.02,.05,.1,.2,.35]):
  rr=[r for r in records if r['model'].startswith('random') and r['margin']==m]; xval=[r['Un']*r['sup_xdot']/r['mu']**2 for r in rr]; ax[0].scatter(xval,[r['sup_error'] for r in rr],s=10,color=colors[j],label=f'm={m:g}'); ax[0].scatter(xval,[r['linearized_sup'] for r in rr],s=8,marker='x',color=colors[j]); ax[0].scatter(xval,[r['local_bound'] for r in rr],s=8,marker='_',color=colors[j])
 ax[0].set(xscale='log',yscale='log',xlabel=r'$||U|| sup||xdot||/mu^2$',ylabel='empirical sup lag'); ax[0].legend(); ax[0].grid(True,which='both',alpha=.2)
 ax[1].scatter([r['linearized_sup'] for r in records],[r['sup_error'] for r in records],s=9,alpha=.5); hi=max(r['sup_error'] for r in records); ax[1].plot([1e-12,hi],[1e-12,hi],'k--'); ax[1].set(xscale='log',yscale='log',xlabel='linearized prediction',ylabel='empirical lag'); ax[1].grid(True,which='both',alpha=.2); fig.tight_layout(); fig.savefig(OUT+'/verify_tracking_bound.png',dpi=160)
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': run()
