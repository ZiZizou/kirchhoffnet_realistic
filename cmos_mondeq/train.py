"""Train the CMOS monDEQ model on frozen benchmark data.

Adds Algorithm 1 (Differentiable Yield-Certified Training) and a die-yield
evaluation harness on top of the original training script.  Every new flag
defaults to "off", so the historical behaviour is bit-for-bit unchanged when
they are not used.
"""
import argparse,json,math,os,time
import torch
from torch.nn import functional as F
from .model import CMOSMonDEQ,_inv_softplus
from .certificate import certificate,parameter_count

DATASET_CHOICES=['smooth2d','friedman1','friedman2','synthetic','lms_eq','lasso','heat1d']
CERT_DELTAS=(0.05,0.01,0.001)
# Preference order used when a requested bound kind is not implemented yet.
KIND_FALLBACKS=('bernstein','split','gaussian_taylor','proxy','bvh','worstcase_spectral','worstcase_frobenius')
_KIND_CACHE={}

def _as_2d_y(t):
 """Some frozen targets (lms_eq) are stored as 1-D arrays; the model wants (N,out)."""
 t=t.float()
 if t.dim()==1: t=t.unsqueeze(-1)
 return t

def load_data(name,seed):
    try:
        from bench.datasets import load,rmse_raw
        d=load(name)
        for k in ('y_train','y_val','y_test','y_test_ood'):
            if k in d: d[k]=_as_2d_y(d[k])
        return d,rmse_raw,False
    except (ImportError,FileNotFoundError,ValueError):
        if name!='synthetic': print('bench.datasets unavailable; falling back to synthetic data')
        g=torch.Generator().manual_seed(seed); x=torch.rand(2048,2,generator=g); y=(torch.sin(3*x[:,0])+0.5*torch.cos(4*x[:,1]))[:,None]
        return {'x_train':x[:1600],'y_train':y[:1600],'x_val':x[1600:1800],'y_val':y[1600:1800],'x_test':x[1800:],'y_test':y[1800:],'stats':{'y_mean':0.,'y_std':1.}},lambda p,y,s:torch.mean((p-y)**2).sqrt(),True

# ---------------------------------------------------------------- yield bound
def _resolve_kind(model,kind,sigma,delta,leak_sigma):
 """Return an implemented bound kind, falling back to another one if needed."""
 if kind in _KIND_CACHE: return _KIND_CACHE[kind]
 from . import yield_bound as yb
 chosen=kind
 for k in (kind,)+tuple(x for x in KIND_FALLBACKS if x!=kind):
  try:
   yb.phi(model,sigma,delta,leak_sigma=leak_sigma,kind=k); chosen=k; break
  except Exception: continue
 if chosen!=kind: print(f'[yield] kind {kind!r} unavailable; using {chosen!r}',flush=True)
 _KIND_CACHE[kind]=chosen; return chosen

def _nominal_lambda_min(model):
 """lambda_min of the nominal certified operator diag(gamma)-s_max*sym(W)."""
 try:
  from . import yield_bound as yb
  if hasattr(yb,'nominal_operator'): M=yb.nominal_operator(model)
  else:
   q,d,l=model.quantize_w,model._die,model._leak_die
   try:
    model.quantize_w=False; model._die=torch.empty(0,device=model.gamma_raw.device); model._leak_die=torch.empty(0,device=model.gamma_raw.device)
    w=model.matrix(); g=torch.nn.functional.softplus(model.gamma_raw)+1e-5
   finally:
    model.quantize_w,model._die,model._leak_die=q,d,l
   M=torch.diag(g)-model.s_max*(w+w.T)/2
  return torch.linalg.eigvalsh((M+M.T)/2).min()
 except Exception:
  return None

def _softplus_hinge(x,scale):
 """scale*softplus(x/scale) -> relu(x) as scale -> 0 (sharp hinge)."""
 if scale and scale>0: return scale*F.softplus(x/scale)
 return torch.clamp(x,min=0.)

def load_init_checkpoint(model,path,learn_margin=False,margin_min=0.):
 """Initialise ``model`` from a checkpoint written by this script.

 The checkpoint is loaded **strictly** (every parameter and buffer must match)
 except in one case: when ``learn_margin`` is on and the checkpoint was trained
 with a *scalar* margin (it then has no ``margin_raw`` entry).  In that case the
 scalar margin of the checkpoint is expanded into the per-unit margins, i.e.
 ``margin_raw`` is initialised so that ``m_i = margin`` for every unit.

 Returns a dict describing what was done (for the run record).
 """
 ck=torch.load(path,map_location='cpu',weights_only=False)
 if not isinstance(ck,dict) or 'model' not in ck:
  raise ValueError('init checkpoint %s is not a train.py checkpoint'%path)
 sd=dict(ck['model'])
 cfg=dict(ck.get('model_config') or {})
 cargs=dict(ck.get('args') or {})
 scalar=None
 if cfg.get('margin') is not None: scalar=float(cfg['margin'])
 elif cargs.get('margin') is not None: scalar=float(cargs['margin'])
 has_raw='margin_raw' in sd
 info={'path':path,'checkpoint_scalar_margin':scalar,
       'checkpoint_has_margin_raw':bool(has_raw)}
 if learn_margin and not has_raw:
  missing,unexpected=model.load_state_dict(sd,strict=False)
  missing=list(missing); unexpected=list(unexpected)
  if unexpected: raise RuntimeError('init checkpoint %s has unexpected keys %s'%(path,unexpected))
  if set(missing)!={'margin_raw'}:
   raise RuntimeError('init checkpoint %s does not match the model (missing %s)'%(path,missing))
  m0=float(scalar) if scalar is not None else float(model.margin)
  raw=_inv_softplus(max(m0-float(margin_min),0.))
  with torch.no_grad(): model.margin_raw.fill_(raw)
  model.margin=m0
  info['mode']='scalar_margin_expanded'
  info['initial_margin']=m0
 else:
  model.load_state_dict(sd)
  info['mode']='strict'
 return info

def yield_terms(model,sigma,delta,leak_sigma=None,kind='bernstein',tau=0.05,alpha=1.0,softplus_scale=0.05):
 """Differentiable certified-margin quantities for the nominal crossbar.

 margin  : lambda_min(certified operator) - Phi  (must stay positive for a yield certificate)
 phi     : certified perturbation threshold
 penalty : softplus(hinge) part of the regulariser, i.e. softplus(alpha*Phi - lambda_min)
 """
 from . import yield_bound as yb
 ls=sigma if leak_sigma is None else float(leak_sigma)
 kind=_resolve_kind(model,kind,sigma,delta,ls)
 try: phi_val=yb.phi(model,sigma,delta,leak_sigma=ls,kind=kind,smooth_tau=tau)
 except TypeError: phi_val=yb.phi(model,sigma,delta,leak_sigma=ls,kind=kind)
 try: margin=yb.yield_margin(model,sigma,delta,leak_sigma=ls,kind=kind,smooth_tau=tau)
 except TypeError:
  # fallback: margin = lambda_min(nominal certified operator) - Phi
  lam0=_nominal_lambda_min(model)
  if lam0 is None: raise RuntimeError('cannot compute the nominal certified operator for the yield regulariser')
  margin=lam0-phi_val
 lam_min=margin+phi_val
 hinge=alpha*phi_val-lam_min
 return {'phi':phi_val,'lambda_min':lam_min,'margin':margin,'hinge':hinge,
         'penalty':_softplus_hinge(hinge,softplus_scale),'kind':kind,
         'nominal_lambda_min':_nominal_lambda_min(model)}

# ---------------------------------------------------------------- die evaluation
def _readout_features(model,z,x):
 """Design matrix rows matching predict_from_state (readout, optional skip, bias)."""
 mode=model.readout_mode
 feat=z if mode=='u' else (model.sigma(z) if mode=='z' else torch.cat((z,model.sigma(z)),dim=-1))
 cols=[feat]
 if getattr(model,'skip_layer',None) is not None: cols.append(x)
 cols.append(torch.ones(x.shape[0],1,dtype=feat.dtype,device=feat.device))
 return torch.cat(cols,dim=-1)

def _ridge_refit(model,z_cal,x_cal,y_cal,z_test,x_test,ridge=1e-6):
 """Per-die ridge refit of the readout (+skip) on die equilibrium features."""
 A=_readout_features(model,z_cal,x_cal).double(); Y=y_cal.double()
 G=A.T@A; p=G.shape[0]
 lam=ridge*float(torch.diagonal(G).sum())/max(1,p)
 W=torch.linalg.solve(G+lam*torch.eye(p,dtype=G.dtype,device=G.device),A.T@Y)
 F=_readout_features(model,z_test,x_test).double()
 return F@W

def _qstats(vals):
 if not vals: return {'mean':None,'median':None,'q90':None,'n':0}
 t=torch.as_tensor(vals,dtype=torch.float64)
 return {'mean':float(t.mean()),'median':float(t.median()),'q90':float(torch.quantile(t,0.9)),'n':int(t.numel())}

@torch.no_grad()
def evaluate_dies(model,args,xtest,ytest,xtrain,ytrain,stats,rmse_raw,sigmas):
 """Per-sigma die statistics: empirical yield, lambda_min spread, die RMSE, certificates."""
 from . import yield_bound as yb
 kind=_resolve_kind(model,args.yield_kind,args.yield_sigma,args.yield_delta,args.yield_leak_sigma)
 n_dies=int(args.eval_dies); rmse_n=min(n_dies,int(args.eval_rmse_dies))
 xte, yte = xtest, ytest
 if args.eval_test_samples and args.eval_test_samples<len(xtest):
  xte, yte = xtest[:args.eval_test_samples], ytest[:args.eval_test_samples]
 n_cal=min(512,len(xtrain)); xcal, ycal = xtrain[:n_cal], ytrain[:n_cal]
 max_iter=int(args.eval_max_iter) if args.eval_max_iter else int(args.max_iter)
 tol=float(args.eval_tol) if args.eval_tol else float(args.tol)
 out={}
 for sigma in sigmas:
  # a die at level sigma mismatches W and the leak at that level, unless the
  # user pinned an explicit leak sigma
  leak=float(args.yield_leak_sigma) if args.yield_leak_sigma is not None else float(sigma)
  # certificates are properties of the nominal crossbar (no die applied)
  cert={}
  for delta in CERT_DELTAS:
   try:
    m=yb.yield_margin(model,sigma,delta,leak_sigma=leak,kind=kind)
    cert[f'delta_{delta}']={'margin':float(m),'certified':bool(float(m)>0)}
   except Exception as exc:
    cert[f'delta_{delta}']={'margin':None,'certified':None,'error':str(exc)}
  # cheap lambda_min for every die (batched eigvalsh)
  lams=[]; chunk=max(1,min(64,256//max(1,model.n)))
  for start in range(0,n_dies,chunk):
   b=min(chunk,n_dies-start)
   Ws=torch.empty(b,model.n,model.n); Gs=torch.empty(b,model.n)
   for j in range(b):
    model.set_die(10000+start+j,sigma,leak_sigma=leak,components=args.eval_components)
    Ws[j]=model.matrix().detach(); Gs[j]=model.gamma.detach()
   M=torch.diag_embed(Gs)-model.s_max*(Ws+Ws.transpose(-1,-2))/2
   lams.append(torch.linalg.eigvalsh(M).amin(dim=-1))
  lam=torch.cat(lams) if lams else torch.zeros(0)
  stable=lam>0
  rows=[]
  for i in range(rmse_n):
   model.set_die(10000+i,sigma,leak_sigma=leak,components=args.eval_components)
   z,info=model.equilibrium(xte,tol,max_iter)
   pred=model.predict_from_state(z,xte)
   rn=float((pred-yte).square().mean().sqrt()); rr=float(rmse_raw(pred,yte,stats))
   row={'die':10000+i,'stable':bool(stable[i]) if i<len(stable) else None,
        'rmse_normalized':rn,'rmse_raw':rr,
        'cap_hits':int(info['cap_hit'].sum()),'nonconverged':int((~info['converged']).sum()),
        'mean_iter':float(info['mean_iter'])}
   if args.eval_readout_refit:
    zc,_=model.equilibrium(xcal,tol,max_iter)
    pred2=_ridge_refit(model,zc,xcal,ycal,z,xte)
    row['refit_rmse_normalized']=float((pred2-yte.double()).square().mean().sqrt())
    row['refit_rmse_raw']=float(rmse_raw(pred2.float(),yte,stats))
   rows.append(row)
  model.clear_die()
  st=[r for r in rows if r['stable']]
  out[f'{sigma:g}']={'sigma':float(sigma),'n_dies':n_dies,'kind':kind,
    'empirical_yield':float(stable.float().mean()) if len(stable) else None,
    'lambda_min_median':float(lam.median()) if len(lam) else None,
    'lambda_min_q05':float(torch.quantile(lam,0.05)) if len(lam) else None,
    'lambda_min_mean':float(lam.mean()) if len(lam) else None,
    'lambda_min_max':float(lam.max()) if len(lam) else None,
    'n_stable':int(stable.sum()),
    'certified':cert,
    'rmse_dies_evaluated':len(rows),
    'rmse_normalized_stable':_qstats([r['rmse_normalized'] for r in st]),
    'rmse_raw_stable':_qstats([r['rmse_raw'] for r in st]),
    'rmse_normalized_all':_qstats([r['rmse_normalized'] for r in rows]),
    'rmse_raw_all':_qstats([r['rmse_raw'] for r in rows]),
    'cap_hit_samples':int(sum(r['cap_hits'] for r in rows)),
    'nonconverged_samples':int(sum(r['nonconverged'] for r in rows)),
    'dies':rows}
  if args.eval_readout_refit:
   out[f'{sigma:g}']['refit_rmse_normalized_stable']=_qstats([r['refit_rmse_normalized'] for r in st if 'refit_rmse_normalized' in r])
   out[f'{sigma:g}']['refit_rmse_raw_stable']=_qstats([r['refit_rmse_raw'] for r in st if 'refit_rmse_raw' in r])
   out[f'{sigma:g}']['refit_rmse_normalized_all']=_qstats([r['refit_rmse_normalized'] for r in rows if 'refit_rmse_normalized' in r])
   out[f'{sigma:g}']['refit_rmse_raw_all']=_qstats([r['refit_rmse_raw'] for r in rows if 'refit_rmse_raw' in r])
 return out

def build_parser():
 p=argparse.ArgumentParser()
 p.add_argument('--dataset',choices=DATASET_CHOICES,default='synthetic')
 p.add_argument('--hidden',type=int,default=16); p.add_argument('--rank',type=int)
 p.add_argument('--readout',choices=['u','z','uz'],default='u'); p.add_argument('--skip',action='store_true')
 p.add_argument('--gamma0',type=float,default=.5); p.add_argument('--alpha',type=float,default=.01)
 p.add_argument('--input-scale',type=float,default=1.); p.add_argument('--margin',type=float,default=.1)
 p.add_argument('--epochs',type=int,default=10); p.add_argument('--lr',type=float,default=1e-3)
 p.add_argument('--wd',type=float,default=1e-4); p.add_argument('--batch',type=int,default=256)
 p.add_argument('--seed',type=int,default=0); p.add_argument('--grad',choices=['ift-dense','ift-gmres','unroll'],default='ift-dense')
 p.add_argument('--tol',type=float,default=1e-6); p.add_argument('--max-iter',type=int,default=200)
 p.add_argument('--quantize',action='store_true'); p.add_argument('--mismatch-sigma',type=float,default=0.)
 p.add_argument('--mismatch-components',default='W'); p.add_argument('--mismatch-offset-sigma',type=float,default=0.)
 p.add_argument('--mismatch-sigmas',default=''); p.add_argument('--mismatch-train',action='store_true')
 p.add_argument('--compliance',action='store_true'); p.add_argument('--threads',type=int,default=8)
 p.add_argument('--target-params',type=int); p.add_argument('--checkpoint',default=None)
 # --- new: data subsampling
 p.add_argument('--max-train',type=int,default=0,help='subsample the train split to the first N samples (0 = all)')
 # --- new: Algorithm 1 (differentiable yield-certified training)
 p.add_argument('--yield-lambda',type=float,default=0.,help='weight of the yield-certified regulariser (0 = off)')
 p.add_argument('--yield-sigma',type=float,default=0.116)
 p.add_argument('--yield-leak-sigma',type=float,default=None,help='leak mismatch sigma (default: same as --yield-sigma)')
 p.add_argument('--yield-delta',type=float,default=0.01)
 p.add_argument('--yield-kind',default='bernstein')
 p.add_argument('--yield-alpha',type=float,default=1.0)
 p.add_argument('--yield-tau',type=float,default=0.05,help='smooth-max temperature for the bound (0 = hard max)')
 p.add_argument('--yield-every',type=int,default=1,help='compute the regulariser every k batches')
 p.add_argument('--yield-softplus-scale',type=float,default=0.05,help='hinge sharpness of the softplus penalty')
 # --- new: die-yield evaluation
 p.add_argument('--eval-dies',type=int,default=0,help='number of mismatch dies per sigma (0 = off)')
 p.add_argument('--eval-sigmas',default='0.07,0.116,0.15,0.20')
 p.add_argument('--eval-components',default='W,leak')
 p.add_argument('--eval-readout-refit',action='store_true')
 p.add_argument('--eval-rmse-dies',type=int,default=50,help='dies (of the first --eval-dies) that also get a test RMSE')
 p.add_argument('--eval-test-samples',type=int,default=0,help='subsample the test split for die RMSE (0 = all)')
 p.add_argument('--eval-max-iter',type=int,default=0,help='Newton iteration cap for the die evaluation (0 = use --max-iter)')
 p.add_argument('--eval-tol',type=float,default=0.,help='Newton tolerance for the die evaluation (0 = use --tol)')
 p.add_argument('--out-json',default=None,help='write the final summary JSON to this path')
 # --- new: per-unit learnable margins (Algorithm 1 selective margin allocation)
 p.add_argument('--learn-margin',action='store_true',help='learn a per-unit margin m_i=margin_min+softplus(raw_i)')
 p.add_argument('--margin-min',type=float,default=0.,help='lower bound of the per-unit learnable margin')
 p.add_argument('--margin-l1',type=float,default=0.,help='penalty lambda*mean(m_i) expressing that margin costs accuracy/bandwidth')
 p.add_argument('--init-checkpoint',default=None,help='initialise the weights from a train.py checkpoint before training')
 p.add_argument('--yield-warmup',type=int,default=0,help='ramp the yield penalty linearly from 0 over the first E epochs (0 = no ramp)')
 return p

def main(argv=None):
 a=build_parser().parse_args(argv)
 mismatch_sigmas={}
 for item in a.mismatch_sigmas.split(','):
  if item.strip():
   k,v=item.split('=',1); mismatch_sigmas[k.strip()]=float(v)
 if a.checkpoint is None:
  # lead fix: a shared default path let concurrent runs overwrite each other's best checkpoint
  a.checkpoint=f'cmos_mondeq_best_{a.dataset}_m{a.margin}_s{a.seed}_{os.getpid()}.pt'
 torch.set_num_threads(a.threads); torch.manual_seed(a.seed); data,rmse_raw,fallback=load_data(a.dataset,a.seed)
 def pick(*keys):
  for k in keys:
   if k in data:return data[k].float()
  raise KeyError('missing dataset fields '+str(keys))
 xt=pick('x_train','X_train'); yt=pick('y_train','y_train_norm'); xv=pick('x_val','X_val'); yv=pick('y_val','y_val_norm'); xtest=pick('x_test','X_test'); ytest=pick('y_test','y_test_norm'); stats=data['stats']; d=xt.shape[-1]; out=yt.shape[-1]
 if 'y_mean' in data and 'y_std' in data: stats={**stats,'y_mean':float(data['y_mean']),'y_std':float(data['y_std'])}
 if a.max_train and a.max_train<len(xt):
  xt=xt[:a.max_train]; yt=yt[:a.max_train]
 if a.target_params:
  def count_for(n):
   r=n if a.rank is None else min(int(a.rank),n)
   return 2*n + (r*n)*(3 if a.rank is not None else 2) + n*d+n + (n*(2 if a.readout=='uz' else 1))*out+out + (d*out if a.skip else 0)
  _,a.hidden,budget_count=min((abs(count_for(n)-a.target_params),n,count_for(n)) for n in range(1,2049))
  if abs(budget_count-a.target_params)>0.02*a.target_params: raise ValueError(f'No architecture at requested rank/readout/skip is within 2% of budget: nearest={budget_count}, target={a.target_params}')
 model=CMOSMonDEQ(d,a.hidden,out,margin=a.margin,gamma0=a.gamma0,alpha=a.alpha,input_scale=a.input_scale,low_rank=a.rank,readout=a.readout,skip=a.skip,quantize_w=a.quantize,mismatch_sigma=a.mismatch_sigma,output_compliance=a.compliance,learn_margin=a.learn_margin,margin_min=a.margin_min); init_info=load_init_checkpoint(model,a.init_checkpoint,a.learn_margin,a.margin_min) if a.init_checkpoint else None; opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.wd); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs); print(json.dumps({'parameter_count':parameter_count(model),'target_params':a.target_params,'hidden':a.hidden,'rank':a.rank,'readout':a.readout,'skip':a.skip,'dataset_fallback':fallback,'thread_count':a.threads,'init_checkpoint':init_info}))
 use_yield=a.yield_lambda>0
 best=float('inf'); best_raw=float('inf'); best_epoch=-1; start_all=time.time(); max_caps=0; min_margin=float('inf'); curve=[]
 for epoch in range(a.epochs):
  start=time.time(); model.train(); order=torch.randperm(len(xt)); losses=[]; fwd=[]; caps=[]; residual=[]; gn={}; bwd_it=[]; bwd_res=[]; hubers=[]
  # --yield-warmup E: ramp the yield penalty linearly from 0 over the first E epochs
  lam_eff=a.yield_lambda*(min(1.0,(epoch+1)/float(a.yield_warmup)) if a.yield_warmup>0 else 1.0)
  for batch_index,ids in enumerate(order.split(a.batch)):
   if a.mismatch_train: model.set_die(a.seed+epoch*100000+batch_index,a.mismatch_sigma,components=a.mismatch_components.split(','),offset_sigma=a.mismatch_offset_sigma,sigmas=mismatch_sigmas)
   xb,yb=xt[ids],yt[ids]; opt.zero_grad(set_to_none=True); pred,info=model(xb,True,grad=a.grad,tol=a.tol,max_iter=a.max_iter); loss=F.huber_loss(pred,yb,delta=1.); hubers.append(float(loss.detach()))
   if use_yield and (batch_index % max(1,a.yield_every))==0:
    terms=yield_terms(model,a.yield_sigma,a.yield_delta,leak_sigma=a.yield_leak_sigma,kind=a.yield_kind,tau=a.yield_tau,alpha=a.yield_alpha,softplus_scale=a.yield_softplus_scale)
    loss=loss+lam_eff*terms['penalty']
   if a.margin_l1>0 and a.learn_margin:
    # "margin costs accuracy/bandwidth": a soft cost on the mean per-unit margin.
    loss=loss+a.margin_l1*model.margin_vector.mean()
   loss.backward(); losses.append(float(loss.detach()));
   for name,param in model.named_parameters():
    if param.grad is not None: gn[name]=gn.get(name,0.)+float(param.grad.norm())
   from . import implicit
   q=implicit.LAST_BACKWARD_INFO
   bwd_it+=q.get('iterations',[]); bwd_res+=q.get('relative_residual',[]); opt.step()
   fwd.extend(info['n_iter'].tolist()); caps.extend(info['cap_hit'].tolist()); residual.extend(info['final_residual'].tolist())
  sched.step(); model.eval()
  with torch.no_grad(): uz,vi=model.equilibrium(xv,a.tol,a.max_iter); pv=model.predict_from_state(uz,xv); valn=float((pv-yv).square().mean().sqrt()); valraw=float(rmse_raw(pv,yv,stats))
  cert=certificate(model); max_caps=max(max_caps,sum(caps)); min_margin=min(min_margin,float(cert['structural_margin_realized'])); record={'epoch':epoch,'train_loss':sum(losses)/max(1,len(losses)),'val_rmse_normalized':valn,'val_rmse_raw':valraw,'fwd_iters_mean':sum(fwd)/max(1,len(fwd)),'fwd_iters_max':max(fwd,default=0),'cap_hits':sum(caps),'max_residual':max(residual,default=0),'bwd_gmres_iters_mean':sum(bwd_it)/max(1,len(bwd_it)),'bwd_relative_residual':max(bwd_res,default=0),'structural_margin':cert['structural_margin_realized'],'grad_norms':gn,'sec_per_epoch':time.time()-start}
  if a.learn_margin:
   mv=model.margin_vector.detach(); record['margin_mean']=float(mv.mean()); record['margin_min']=float(mv.min()); record['margin_max']=float(mv.max())
  if use_yield:
   with torch.no_grad(): terms=yield_terms(model,a.yield_sigma,a.yield_delta,leak_sigma=a.yield_leak_sigma,kind=a.yield_kind,tau=a.yield_tau,alpha=a.yield_alpha,softplus_scale=a.yield_softplus_scale)
   record['train_huber']=sum(hubers)/max(1,len(hubers))
   record['yield_margin']=float(terms['margin']); record['phi']=float(terms['phi']); record['lambda_min']=float(terms['lambda_min']); record['yield_penalty']=float(lam_eff*terms['penalty']); record['yield_lambda_eff']=float(lam_eff)
   record['yield_kind']=terms['kind']
   if terms['nominal_lambda_min'] is not None: record['nominal_lambda_min']=float(terms['nominal_lambda_min']); record['nominal_margin']=float(terms['nominal_lambda_min']-terms['phi'])
  curve.append({k:v for k,v in record.items() if k!='grad_norms'})
  print(json.dumps(record),flush=True)
  if valn<best:
   best=valn; best_raw=valraw; best_epoch=epoch; torch.save({'model':model.state_dict(),'args':vars(a),'model_config':{'input_dim':d,'hidden_dim':a.hidden,'output_dim':out,'margin':a.margin,'gamma0':a.gamma0,'alpha':a.alpha,'input_scale':a.input_scale,'low_rank':a.rank,'readout':a.readout,'skip':a.skip,'quantize_w':a.quantize,'mismatch_sigma':a.mismatch_sigma,'output_compliance':a.compliance,'learn_margin':a.learn_margin,'margin_min':a.margin_min},'best_val_rmse_normalized':best,'best_val_rmse_raw':best_raw,'best_epoch':epoch},a.checkpoint)
 elapsed=time.time()-start_all; ckpt=torch.load(a.checkpoint,map_location=xt.device,weights_only=False); model.load_state_dict(ckpt['model']); model.eval()
 with torch.no_grad(): z,ti=model.equilibrium(xtest,a.tol,a.max_iter); pt=model.predict_from_state(z,xtest); testn=float((pt-ytest).square().mean().sqrt()); testraw=float(rmse_raw(pt,ytest,stats))
 summary={'args':vars(a),'parameter_count':parameter_count(model),'best_val_rmse_normalized':best,'best_val_rmse_raw':best_raw,'best_epoch':best_epoch,'test_rmse_normalized':testn,'test_rmse_raw':testraw,'wall_time_sec':elapsed,'max_cap_hits':max_caps,'min_structural_margin':min_margin}
 if a.learn_margin:
  mv=model.margin_vector.detach()
  summary['margin_allocation']={'min':float(mv.min()),'mean':float(mv.mean()),'max':float(mv.max()),'margin_min':float(a.margin_min),'per_unit':[float(v) for v in mv]}
 # out-of-distribution test split (heat1d ships one)
 if 'x_test_ood' in data or 'X_test_ood' in data:
  xo=pick('x_test_ood','X_test_ood'); yo=pick('y_test_ood','y_test_ood')
  with torch.no_grad(): zo,_=model.equilibrium(xo,a.tol,a.max_iter); po=model.predict_from_state(zo,xo)
  summary['test_ood_rmse_normalized']=float((po-yo).square().mean().sqrt()); summary['test_ood_rmse_raw']=float(rmse_raw(po,yo,stats))
 if use_yield:
  summary['yield_config']={'lambda':a.yield_lambda,'sigma':a.yield_sigma,'leak_sigma':a.yield_leak_sigma if a.yield_leak_sigma is not None else a.yield_sigma,'delta':a.yield_delta,'kind':a.yield_kind,'alpha':a.yield_alpha,'tau':a.yield_tau,'every':a.yield_every,'softplus_scale':a.yield_softplus_scale,'warmup':a.yield_warmup}
 if a.eval_dies and a.eval_dies>0:
  sigmas=[float(s) for s in a.eval_sigmas.split(',') if s.strip()]
  summary['die_evaluation']=evaluate_dies(model,a,xtest,ytest,xt,yt,stats,rmse_raw,sigmas)
  summary['die_evaluation']['_config']={'n_dies':a.eval_dies,'sigmas':sigmas,'components':a.eval_components,'readout_refit':bool(a.eval_readout_refit),'rmse_dies':min(int(a.eval_dies),int(a.eval_rmse_dies)),'test_samples':int(a.eval_test_samples) if a.eval_test_samples else len(xtest),'max_iter':int(a.eval_max_iter) if a.eval_max_iter else int(a.max_iter),'tol':float(a.eval_tol) if a.eval_tol else float(a.tol)}
 summary['training_curve']=curve
 print(json.dumps({'final_evaluation':summary}),flush=True)
 os.makedirs('runs',exist_ok=True)
 with open('runs/index.jsonl','a') as f: f.write(json.dumps({k:v for k,v in summary.items() if k!='training_curve'})+'\n')
 if a.out_json:
  path=os.path.abspath(a.out_json); os.makedirs(os.path.dirname(path) or '.',exist_ok=True)
  with open(path,'w') as f: json.dump(summary,f,indent=2,default=float)
  print(json.dumps({'wrote_json':path}),flush=True)
if __name__=='__main__': main()
