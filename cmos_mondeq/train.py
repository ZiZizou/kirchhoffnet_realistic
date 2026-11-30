"""Small synthetic smooth regression smoke-training CLI."""
import argparse,json,torch
from torch import nn
from .model import CMOSMonDEQ
from .certificate import certificate,parameter_count

def main():
 p=argparse.ArgumentParser(); p.add_argument('--dataset',default='synthetic'); p.add_argument('--hidden',type=int,default=16); p.add_argument('--epochs',type=int,default=10); p.add_argument('--lr',type=float,default=.01); p.add_argument('--seed',type=int,default=0); p.add_argument('--output-compliance',action='store_true'); a=p.parse_args()
 torch.manual_seed(a.seed); x=torch.rand(256,2); y=(torch.sin(3*x[:,0])+0.5*torch.cos(4*x[:,1]))[:,None]; model=CMOSMonDEQ(2,a.hidden,1,output_compliance=a.output_compliance); opt=torch.optim.Adam(model.parameters(),lr=a.lr)
 for epoch in range(a.epochs):
  opt.zero_grad(); pred,info=model(x,True); loss=((pred-y)**2).mean(); loss.backward(); norms={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.grad is not None}; opt.step()
  with torch.no_grad(): val=((model(x)-y)**2).mean().item()
  print(json.dumps({'epoch':epoch,'train_rmse':float(loss.detach().sqrt()),'val_rmse':val,'mean_solver_iters':info['n_iter'],'max_solver_iters':info['n_iter'],'cap_hits':int(info.get('cap_hit',False)),'residual':info['final_residual'],'lambda_min_margin':certificate(model)['lambda_min_certificate'],'grad_norms':norms,'parameters':parameter_count(model)}))
if __name__=='__main__': main()
