"""CPU MLP reference runs: fixed Huber, AdamW, cosine LR, fixed epoch counts."""
import json, math, os
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from datasets import load,rmse_raw

ROOT=Path(__file__).resolve().parent
TARGETS={'friedman1':6821,'friedman2':6763,'friedman2_small':1069,'smooth2d':9937}
def find_widths(indim,target):
    best=None
    for depth in (1,2,3,4):
        # brute-force uniform width then allow last hidden width +/- 80
        for w in range(4,111):
            for last in range(4,111):
                widths=[w]*(depth-1)+[last]
                dims=[indim]+widths+[1]
                count=sum((a+1)*b for a,b in zip(dims[:-1],dims[1:]))
                err=abs(count-target)
                if best is None or err<best[0]:best=(err,widths,count)
                if err==0:return widths,count
    return best[1],best[2]
def make_model(indim,widths):
    layers=[]; d=indim
    for w in widths: layers.extend([nn.Linear(d,w),nn.Tanh()]);d=w
    layers.append(nn.Linear(d,1)); return nn.Sequential(*layers)
def run_one(name,epochs,seed,batch_size=4096):
    dname='friedman2' if name=='friedman2_small' else name
    data=load(dname); x=data['X_train']; y=data['y_train']; stats=data['stats']
    target=TARGETS[name]; widths,count=find_widths(x.shape[1],target)
    if name=='friedman1': widths=[55,55,55]; count=sum((a+1)*b for a,b in zip([x.shape[1]]+widths,[*widths,1]))
    torch.manual_seed(seed); model=make_model(x.shape[1],widths)
    opt=torch.optim.AdamW(model.parameters(),lr=4.43e-3,weight_decay=6.7e-3)
    loader=DataLoader(TensorDataset(x,y),batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    for _ in range(epochs):
        model.train()
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True); loss=nn.functional.huber_loss(model(xb),yb,delta=1.);loss.backward();opt.step()
        sched.step()
    model.eval(); result={'dataset':name,'epochs':epochs,'seed':seed,'params':sum(p.numel() for p in model.parameters()),'widths':widths,'batch_size':batch_size,'lr':.00443,'weight_decay':.0067,'scheduler':'cosine annealing to zero','optimizer':'AdamW','loss':'Huber(delta=1) normalized targets'}
    with torch.no_grad():
        for split in ('val','test'):
            yp=model(data['X_'+split]); yt=data['y_'+split]
            result[split+'_rmse_normalized']=float(torch.mean((yp-yt)**2).sqrt())
            result[split+'_rmse_raw']=float(rmse_raw(yp,yt,stats))
    return result
def main():
    torch.set_num_threads(min(4,int(os.environ.get('OMP_NUM_THREADS','4')))); torch.set_num_interop_threads(1)
    jobs=[]
    for nm in TARGETS:
        epochs_list=(400,800) if nm=='friedman1' else (400,)
        for ep in epochs_list:
            for seed in range(3): jobs.append((nm,ep,seed))
    outpath=ROOT/'results'/'mlp_baseline.json'
    results=json.loads(outpath.read_text()).get('runs',[]) if outpath.exists() else []
    done={(r['dataset'],r['epochs'],r['seed']) for r in results}
    for i,(nm,ep,seed) in enumerate(jobs,1):
        if (nm,ep,seed) in done: continue
        print(f'[{i}/{len(jobs)}] {nm} epochs={ep} seed={seed}',flush=True)
        result=run_one(nm,ep,seed);results.append(result);done.add((nm,ep,seed))
        outpath.write_text(json.dumps({'settings':{'threads':torch.get_num_threads(),'scheduler':'cosine annealing','seeds':[0,1,2]},'runs':results},indent=2)+'\n')
    print('complete',flush=True)
if __name__=='__main__':main()
