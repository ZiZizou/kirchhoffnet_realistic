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
        return {'x_train':x[:1600],'y_train':y[:1600],'x_val':x[1600:],'y_val':y[1600:],'stats':{'y_mean':0.,'y_std':1.}},lambda p,y,s:torch.mean((p-y)**2).sqrt(),True

def main():
 p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['smooth2d','friedman1','friedman2','synthetic'],default='synthetic'); p.add_argument('--hidden',type=int,default=16); p.add_argument('--rank',type=int); p.add_argument('--margin',type=float,default=.1); p.add_argument('--epochs',type=int,default=10); p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--wd',type=float,default=1e-4); p.add_argument('--batch',type=int,default=256); p.add_argument('--seed',type=int,default=0); p.add_argument('--grad',choices=['ift-dense','ift-gmres','unroll'],default='ift-dense'); p.add_argument('--tol',type=float,default=1e-6); p.add_argument('--max-iter',type=int,default=200); p.add_argument('--quantize',action='store_true'); p.add_argument('--mismatch-sigma',type=float,default=0.); p.add_argument('--mismatch-train',action='store_true'); p.add_argument('--compliance',action='store_true'); p.add_argument('--threads',type=int,default=8); p.add_argument('--target-params',type=int); p.add_argument('--checkpoint',default='cmos_mondeq_best.pt'); a=p.parse_args()
 torch.set_num_threads(a.threads); torch.manual_seed(a.seed); data,rmse_raw,fallback=load_data(a.dataset,a.seed)
 def pick(*keys):
  for k in keys:
   if k in data:return data[k].float()
  raise KeyError('missing dataset fields '+str(keys))
 xt=pick('x_train','X_train'); yt=pick('y_train','y_train_norm'); xv=pick('x_val','X_val'); yv=pick('y_val','y_val_norm'); stats=data['stats']; d=xt.shape[-1]; out=yt.shape[-1]
 if a.target_params:
  # exact count varies quadratically; select nearest hidden width.
  counts=[]
  for n in range(1,4097): counts.append((abs(n-(a.target_params)),n))
  # avoid allocating models in the search: P=n²+4n+nd+n*out+out (A,S, gamma, bias, input/readout)
  n=min(range(1,4097),key=lambda z:abs((z*z+4*z+z*d+z*out+out)-a.target_params)); a.hidden=n
 model=CMOSMonDEQ(d,a.hidden,out,margin=a.margin,quantize_w=a.quantize,mismatch_sigma=a.mismatch_sigma,output_compliance=a.compliance); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.wd); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs); print(json.dumps({'parameter_count':parameter_count(model),'hidden':a.hidden,'dataset_fallback':fallback,'thread_count':a.threads}))
 best=float('inf')
 for epoch in range(a.epochs):
  start=time.time(); model.train(); order=torch.randperm(len(xt)); losses=[]; fwd=[]; caps=[]; residual=[]; gn={}; bwd_it=[]; bwd_res=[]
  for batch_index,ids in enumerate(order.split(a.batch)):
   if a.mismatch_train: model.set_die(a.seed+epoch*100000+batch_index,a.mismatch_sigma)
   xb,yb=xt[ids],yt[ids]; opt.zero_grad(set_to_none=True); pred,info=model(xb,True,grad=a.grad,tol=a.tol,max_iter=a.max_iter); loss=F.huber_loss(pred,yb,delta=1.); loss.backward(); losses.append(float(loss.detach()));
   for name,param in model.named_parameters():
    if param.grad is not None: gn[name]=gn.get(name,0.)+float(param.grad.norm())
   from . import implicit
   q=implicit.LAST_BACKWARD_INFO
   bwd_it+=q.get('iterations',[]); bwd_res+=q.get('relative_residual',[]); opt.step()
   fwd.extend(info['n_iter'].tolist()); caps.extend(info['cap_hit'].tolist()); residual.extend(info['final_residual'].tolist())
  sched.step(); model.eval()
  with torch.no_grad(): uz,vi=model.equilibrium(xv,a.tol,a.max_iter); pv=model.readout(uz); valn=float((pv-yv).square().mean().sqrt()); valraw=float(rmse_raw(pv,yv,stats))
  cert=certificate(model); record={'epoch':epoch,'train_loss':sum(losses)/max(1,len(losses)),'val_rmse_normalized':valn,'val_rmse_raw':valraw,'fwd_iters_mean':sum(fwd)/max(1,len(fwd)),'fwd_iters_max':max(fwd,default=0),'cap_hits':sum(caps),'max_residual':max(residual,default=0),'bwd_gmres_iters_mean':sum(bwd_it)/max(1,len(bwd_it)),'bwd_relative_residual':max(bwd_res,default=0),'structural_margin':cert['structural_margin_realized'],'grad_norms':gn,'sec_per_epoch':time.time()-start}
  print(json.dumps(record),flush=True)
  if valn<best: best=valn; torch.save({'model':model.state_dict(),'args':vars(a),'best_val_rmse_normalized':best},a.checkpoint)
if __name__=='__main__': main()
