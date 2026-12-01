"""Train the CMOS monDEQ model on frozen benchmark data."""
import argparse,json,time,math
import torch
from torch.nn import functional as F
from .model import CMOSMonDEQ
from .certificate import certificate,parameter_count

def load_data(name,seed):
    try:
        from bench.datasets import load,rmse_raw
        d=load(name); return d,rmse_raw,False
    except (ImportError,FileNotFoundError,ValueError):
        if name!='synthetic': print('bench.datasets unavailable; falling back to synthetic data')
        g=torch.Generator().manual_seed(seed); x=torch.rand(2048,2,generator=g); y=(torch.sin(3*x[:,0])+0.5*torch.cos(4*x[:,1]))[:,None]
        return {'x_train':x[:1600],'y_train':y[:1600],'x_val':x[1600:1800],'y_val':y[1600:1800],'x_test':x[1800:],'y_test':y[1800:],'stats':{'y_mean':0.,'y_std':1.}},lambda p,y,s:torch.mean((p-y)**2).sqrt(),True

def main():
 p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['smooth2d','friedman1','friedman2','synthetic'],default='synthetic'); p.add_argument('--hidden',type=int,default=16); p.add_argument('--rank',type=int); p.add_argument('--readout',choices=['u','z','uz'],default='u'); p.add_argument('--skip',action='store_true'); p.add_argument('--gamma0',type=float,default=.5); p.add_argument('--alpha',type=float,default=.01); p.add_argument('--input-scale',type=float,default=1.); p.add_argument('--margin',type=float,default=.1); p.add_argument('--epochs',type=int,default=10); p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--wd',type=float,default=1e-4); p.add_argument('--batch',type=int,default=256); p.add_argument('--seed',type=int,default=0); p.add_argument('--grad',choices=['ift-dense','ift-gmres','unroll'],default='ift-dense'); p.add_argument('--tol',type=float,default=1e-6); p.add_argument('--max-iter',type=int,default=200); p.add_argument('--quantize',action='store_true'); p.add_argument('--mismatch-sigma',type=float,default=0.); p.add_argument('--mismatch-components',default='W'); p.add_argument('--mismatch-offset-sigma',type=float,default=0.); p.add_argument('--mismatch-sigmas',default=''); p.add_argument('--mismatch-train',action='store_true'); p.add_argument('--compliance',action='store_true'); p.add_argument('--threads',type=int,default=8); p.add_argument('--target-params',type=int); p.add_argument('--checkpoint',default=None); a=p.parse_args()
 mismatch_sigmas={}
 for item in a.mismatch_sigmas.split(','):
  if item.strip():
   k,v=item.split('=',1); mismatch_sigmas[k.strip()]=float(v)
 if a.checkpoint is None:
  # lead fix: a shared default path let concurrent runs overwrite each other's best checkpoint
  import os; a.checkpoint=f'cmos_mondeq_best_{a.dataset}_m{a.margin}_s{a.seed}_{os.getpid()}.pt'
 torch.set_num_threads(a.threads); torch.manual_seed(a.seed); data,rmse_raw,fallback=load_data(a.dataset,a.seed)
 def pick(*keys):
  for k in keys:
   if k in data:return data[k].float()
  raise KeyError('missing dataset fields '+str(keys))
 xt=pick('x_train','X_train'); yt=pick('y_train','y_train_norm'); xv=pick('x_val','X_val'); yv=pick('y_val','y_val_norm'); xtest=pick('x_test','X_test'); ytest=pick('y_test','y_test_norm'); stats=data['stats']; d=xt.shape[-1]; out=yt.shape[-1]
 if 'y_mean' in data and 'y_std' in data: stats={**stats,'y_mean':float(data['y_mean']),'y_std':float(data['y_std'])}
 if a.target_params:
  def count_for(n):
   r=n if a.rank is None else min(int(a.rank),n)
   return 2*n + (r*n)*(3 if a.rank is not None else 2) + n*d+n + (n*(2 if a.readout=='uz' else 1))*out+out + (d*out if a.skip else 0)
  _,a.hidden,budget_count=min((abs(count_for(n)-a.target_params),n,count_for(n)) for n in range(1,2049))
  if abs(budget_count-a.target_params)>0.02*a.target_params: raise ValueError(f'No architecture at requested rank/readout/skip is within 2% of budget: nearest={budget_count}, target={a.target_params}')
 model=CMOSMonDEQ(d,a.hidden,out,margin=a.margin,gamma0=a.gamma0,alpha=a.alpha,input_scale=a.input_scale,low_rank=a.rank,readout=a.readout,skip=a.skip,quantize_w=a.quantize,mismatch_sigma=a.mismatch_sigma,output_compliance=a.compliance); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.wd); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs); print(json.dumps({'parameter_count':parameter_count(model),'target_params':a.target_params,'hidden':a.hidden,'rank':a.rank,'readout':a.readout,'skip':a.skip,'dataset_fallback':fallback,'thread_count':a.threads}))
 best=float('inf'); best_raw=float('inf'); best_epoch=-1; start_all=time.time(); max_caps=0; min_margin=float('inf')
 for epoch in range(a.epochs):
  start=time.time(); model.train(); order=torch.randperm(len(xt)); losses=[]; fwd=[]; caps=[]; residual=[]; gn={}; bwd_it=[]; bwd_res=[]
  for batch_index,ids in enumerate(order.split(a.batch)):
   if a.mismatch_train: model.set_die(a.seed+epoch*100000+batch_index,a.mismatch_sigma,components=a.mismatch_components.split(','),offset_sigma=a.mismatch_offset_sigma,sigmas=mismatch_sigmas)
   xb,yb=xt[ids],yt[ids]; opt.zero_grad(set_to_none=True); pred,info=model(xb,True,grad=a.grad,tol=a.tol,max_iter=a.max_iter); loss=F.huber_loss(pred,yb,delta=1.); loss.backward(); losses.append(float(loss.detach()));
   for name,param in model.named_parameters():
    if param.grad is not None: gn[name]=gn.get(name,0.)+float(param.grad.norm())
   from . import implicit
   q=implicit.LAST_BACKWARD_INFO
   bwd_it+=q.get('iterations',[]); bwd_res+=q.get('relative_residual',[]); opt.step()
   fwd.extend(info['n_iter'].tolist()); caps.extend(info['cap_hit'].tolist()); residual.extend(info['final_residual'].tolist())
  sched.step(); model.eval()
  with torch.no_grad(): uz,vi=model.equilibrium(xv,a.tol,a.max_iter); pv=model.predict_from_state(uz,xv); valn=float((pv-yv).square().mean().sqrt()); valraw=float(rmse_raw(pv,yv,stats))
  cert=certificate(model); max_caps=max(max_caps,sum(caps)); min_margin=min(min_margin,float(cert['structural_margin_realized'])); record={'epoch':epoch,'train_loss':sum(losses)/max(1,len(losses)),'val_rmse_normalized':valn,'val_rmse_raw':valraw,'fwd_iters_mean':sum(fwd)/max(1,len(fwd)),'fwd_iters_max':max(fwd,default=0),'cap_hits':sum(caps),'max_residual':max(residual,default=0),'bwd_gmres_iters_mean':sum(bwd_it)/max(1,len(bwd_it)),'bwd_relative_residual':max(bwd_res,default=0),'structural_margin':cert['structural_margin_realized'],'grad_norms':gn,'sec_per_epoch':time.time()-start}
  print(json.dumps(record),flush=True)
  if valn<best:
   best=valn; best_raw=valraw; best_epoch=epoch; torch.save({'model':model.state_dict(),'args':vars(a),'model_config':{'input_dim':d,'hidden_dim':a.hidden,'output_dim':out,'margin':a.margin,'gamma0':a.gamma0,'alpha':a.alpha,'input_scale':a.input_scale,'low_rank':a.rank,'readout':a.readout,'skip':a.skip,'quantize_w':a.quantize,'mismatch_sigma':a.mismatch_sigma,'output_compliance':a.compliance},'best_val_rmse_normalized':best,'best_val_rmse_raw':best_raw,'best_epoch':epoch},a.checkpoint)
 elapsed=time.time()-start_all; ckpt=torch.load(a.checkpoint,map_location=xt.device,weights_only=False); model.load_state_dict(ckpt['model']); model.eval()
 with torch.no_grad(): z,ti=model.equilibrium(xtest,a.tol,a.max_iter); pt=model.predict_from_state(z,xtest); testn=float((pt-ytest).square().mean().sqrt()); testraw=float(rmse_raw(pt,ytest,stats))
 summary={'args':vars(a),'parameter_count':parameter_count(model),'best_val_rmse_normalized':best,'best_val_rmse_raw':best_raw,'best_epoch':best_epoch,'test_rmse_normalized':testn,'test_rmse_raw':testraw,'wall_time_sec':elapsed,'max_cap_hits':max_caps,'min_structural_margin':min_margin}
 print(json.dumps({'final_evaluation':summary}),flush=True)
 import os
 os.makedirs('runs',exist_ok=True)
 with open('runs/index.jsonl','a') as f: f.write(json.dumps(summary)+'\\n')
if __name__=='__main__': main()
