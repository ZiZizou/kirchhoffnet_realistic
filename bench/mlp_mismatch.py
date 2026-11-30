"""Train and evaluate Friedman2 MLP robustness to multiplicative weight mismatch."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import load, rmse_raw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'mlp_mismatch.json'
CONFIGS = [
    {'name': 'small', 'widths': [9, 93], 'params': 1069, 'lr': 0.01, 'batch': 256},
    {'name': 'large', 'widths': [45, 45, 45, 51], 'params': 6763, 'lr': 0.003, 'batch': 256},
]
EPOCHS = 400
SIGMAS = (0.05, 0.10, 0.20)


def model_for(widths, indim):
    layers, d = [], indim
    for width in widths:
        layers.extend([nn.Linear(d, width), nn.Tanh()])
        d = width
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def fit(conf, data, aware=False):
    torch.manual_seed(0)
    model = model_for(conf['widths'], data['X_train'].shape[1])
    params = sum(p.numel() for p in model.parameters())
    assert params == conf['params'], (params, conf)
    opt = torch.optim.AdamW(model.parameters(), lr=conf['lr'], weight_decay=1e-4)
    loader = DataLoader(TensorDataset(data['X_train'], data['y_train']), batch_size=conf['batch'], shuffle=True, generator=torch.Generator().manual_seed(0), num_workers=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            if aware:
                noisy = {}
                for name, p in model.named_parameters():
                    noisy[name] = p * torch.exp(0.10 * torch.randn_like(p))
                pred = torch.func.functional_call(model, noisy, (xb,))
            else:
                pred = model(xb)
            nn.functional.huber_loss(pred, yb, delta=1.).backward()
            opt.step()
        sched.step()
        if (epoch + 1) % 100 == 0:
            print(f"{conf['name']} aware={aware} epoch={epoch+1}", flush=True)
    return model


def mismatch_metrics(model, data, state, sigma, include_bias):
    records=[]
    for die in range(20):
        torch.manual_seed(die)
        factors={}
        for name, value in state.items():
            if name.endswith('weight') or include_bias:
                factors[name] = torch.exp(sigma * torch.randn_like(value))
            else:
                factors[name] = torch.ones_like(value)
        with torch.no_grad():
            for name,p in model.named_parameters():
                p.copy_(state[name] * factors[name])
            pred=model(data['X_val'])
            score=float(rmse_raw(pred,data['y_val'],data['stats']))
        records.append(score)
    mean=float(np.mean(records)); nominal=float(rmse_raw_from_state(model,data,state))
    return {'mean_raw_rmse':mean,'std_raw_rmse':float(np.std(records)),'worst_raw_rmse':float(np.max(records)),
            'mean_degradation_pct':100*(mean/nominal-1),'std_degradation_pct':100*float(np.std(records))/nominal,
            'worst_degradation_pct':100*(max(records)/nominal-1),'dies':records}


def rmse_raw_from_state(model,data,state):
    with torch.no_grad():
        for name,p in model.named_parameters(): p.copy_(state[name])
        return float(rmse_raw(model(data['X_val']),data['y_val'],data['stats']))


def run_config(conf, data, aware=False):
    ckpt=ROOT/'results'/f"ckpt_{conf['name']}{'_aware' if aware else ''}.pt"
    if ckpt.exists():
        model=model_for(conf['widths'], data['X_train'].shape[1])
        model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    else:
        model=fit(conf,data,aware)
        torch.save(model.state_dict(),ckpt)
    state={k:v.detach().clone() for k,v in model.state_dict().items()}
    nominal=rmse_raw_from_state(model,data,state)
    result={'name':conf['name'],'params':conf['params'],'widths':conf['widths'],'lr':conf['lr'],'batch_size':conf['batch'],'epochs':EPOCHS,'seed':0,'weight_noise_aware':aware,'checkpoint':str(ckpt.relative_to(ROOT.parent)),'nominal_raw_rmse':nominal,'mismatch':{}}
    for sigma in SIGMAS:
        result['mismatch'][str(sigma)]={}
        for biases in (False,True):
            result['mismatch'][str(sigma)]['weights_and_biases' if biases else 'weights_only']=mismatch_metrics(model,data,state,sigma,biases)
            print(f"{conf['name']} aware={aware} sigma={sigma} biases={biases} mean={result['mismatch'][str(sigma)]['weights_and_biases' if biases else 'weights_only']['mean_raw_rmse']:.5f}",flush=True)
    return result


def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    data=load('friedman2')
    results={'protocol':{'dataset':'Friedman2','split':'val','dies':20,'die_seeds':'0-19 per condition','mismatch':'independent exp(sigma*N(0,1)) multiplicative factors per parameter entry; fresh die per metric; weight-noise-aware training draws fresh sigma=0.10 factors per batch','training_epochs':EPOCHS,'seed':0},'runs':[]}
    for conf in CONFIGS:
        results['runs'].append(run_config(conf,data,False))
        OUT.write_text(json.dumps(results,indent=2)+'\n')
    results['runs'].append(run_config(CONFIGS[0],data,True))
    OUT.write_text(json.dumps(results,indent=2)+'\n')
    print('complete',flush=True)

if __name__=='__main__': main()
