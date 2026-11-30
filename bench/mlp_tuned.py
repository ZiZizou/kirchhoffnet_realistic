"""Small-budget hyperparameter tuning for CPU MLP baselines."""
import json, os
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import load, rmse_raw
from mlp_baseline import TARGETS, find_widths, make_model

ROOT = Path(__file__).resolve().parent
CONFIGS = {'friedman2_small': (1069, 'tanh'), 'friedman2': (6763, 'tanh'),
           'friedman1': (6821, 'tanh'), 'smooth2d': (9937, 'tanh')}
GRID = [(lr, batch, act) for lr in (3e-3, 1e-2) for batch in (256, 512) for act in ('tanh', 'silu')]
EPOCHS = 400

def widths_for(name, indim, target):
    widths, _ = find_widths(indim, target)
    if name == 'friedman1': widths = [55,55,55]
    return widths

def run(name, widths, lr, batch, activation, seed):
    dname = 'friedman2' if name == 'friedman2_small' else name
    data = load(dname); x=data['X_train']; y=data['y_train']; stats=data['stats']
    torch.manual_seed(seed)
    layers=[]; d=x.shape[1]
    for w in widths:
        layers += [nn.Linear(d,w), nn.Tanh() if activation=='tanh' else nn.SiLU()]; d=w
    layers += [nn.Linear(d,1)]; model=nn.Sequential(*layers)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    loader=DataLoader(TensorDataset(x,y),batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    for _ in range(EPOCHS):
        model.train()
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True); nn.functional.huber_loss(model(xb),yb,delta=1.).backward(); opt.step()
        sched.step()
    model.eval(); out={'dataset':name,'params':sum(p.numel() for p in model.parameters()),'widths':widths,'lr':lr,'batch_size':batch,'activation':activation,'seed':seed}
    with torch.no_grad():
        for split in ('val','test'):
            yp=model(data['X_'+split]); yt=data['y_'+split]
            out[split+'_rmse_normalized']=float((yp-yt).square().mean().sqrt())
            out[split+'_rmse_raw']=float(rmse_raw(yp,yt,stats))
    return out

def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    only=os.environ.get('MLP_ONLY')  # lead: run one dataset per process, separate JSON
    path=ROOT/'results'/(f'mlp_tuned_{only}.json' if only else 'mlp_tuned.json')
    seed_path=ROOT/'results'/'mlp_tuned.json'
    src=path if path.exists() else seed_path
    results=json.loads(src.read_text()).get('runs',[]) if src.exists() else []
    if only: results=[r for r in results if r['dataset']==only]
    done={(r['dataset'],r['lr'],r['batch_size'],r['activation'],r['seed']) for r in results}
    for name,(target,_) in CONFIGS.items():
        if only and name!=only: continue
        data=load('friedman2' if name=='friedman2_small' else name)
        widths=widths_for(name,data['X_train'].shape[1],target)
        candidates=[]
        for lr,batch,act in GRID:
            key=(name,lr,batch,act,0)
            if key not in done:
                print('tuning',key,flush=True); r=run(name,widths,lr,batch,act,0);results.append(r);done.add(key)
                path.write_text(json.dumps({'settings':{'epochs':EPOCHS,'weight_decay':1e-4,'scheduler':'cosine','loss':'Huber(delta=1)','grid':GRID},'runs':results},indent=2)+'\n')
            else:r=next(r for r in results if (r['dataset'],r['lr'],r['batch_size'],r['activation'],r['seed'])==key)
            candidates.append(r)
        best=min(candidates,key=lambda r:r['val_rmse_normalized'])
        print('best',name,best['lr'],best['batch_size'],best['activation'],best['val_rmse_normalized'],flush=True)
        for seed in (1,2):
            key=(name,best['lr'],best['batch_size'],best['activation'],seed)
            if key not in done:
                print('rerun',key,flush=True);results.append(run(name,widths,best['lr'],best['batch_size'],best['activation'],seed));done.add(key)
                path.write_text(json.dumps({'settings':{'epochs':EPOCHS,'weight_decay':1e-4,'scheduler':'cosine','loss':'Huber(delta=1)','grid':GRID},'runs':results},indent=2)+'\n')
    print('complete',flush=True)
if __name__=='__main__':main()
