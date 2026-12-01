"""Reproducible measured L0/L1 calibration baseline; emits JSON under runs/calib.

The full L2/L3 fit and sensitivity-ranked L4 allocator are explicitly not
implemented here: do not infer their outcomes from these measurements.
Usage: venv/bin/python runs/calib/calibration_ladder.py --checkpoint ... --sigma ...
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, '.')
from cmos_mondeq.eval_convergence import _load
from bench.datasets import rmse_raw


def run(checkpoint, sigma, dies=10, ncal=256, seed_base=7000):
    torch.set_num_threads(1)
    _, m, xv, yv, stats = _load(checkpoint, 'val')
    _, _, xt, yt, _ = _load(checkpoint, 'test')
    xc, yc = xv[:ncal], yv[:ncal]
    n = m.n
    u0, r0, rb0 = m.u.weight.clone(), m.readout.weight.clone(), m.readout.bias.clone()
    sk0 = m.skip_layer.weight.clone() if m.skip_layer is not None else None
    m.clear_die()
    with torch.no_grad():
        un, _ = m.equilibrium(xt, 1e-7, 400)
        nominal = float(rmse_raw(m.predict_from_state(un, xt), yt, stats))
    records=[]
    for seed in range(dies):
        gen=torch.Generator().manual_seed(seed_base+seed)
        dw=torch.exp(sigma*torch.randn(n,n,generator=gen,dtype=xt.dtype))
        dl=torch.exp(sigma*torch.randn(n,generator=gen,dtype=xt.dtype))
        du=torch.exp(sigma*torch.randn(u0.shape,generator=gen,dtype=xt.dtype))
        dr=torch.exp(sigma*torch.randn(r0.shape,generator=gen,dtype=xt.dtype))
        with torch.no_grad():
            m._die=dw; m._leak_die=dl; m.u.weight.copy_(u0*du); m.readout.weight.copy_(r0*dr)
            ut,_=m.equilibrium(xt,1e-7,400)
            before=float(rmse_raw(m.predict_from_state(ut,xt),yt,stats))
            uc,_=m.equilibrium(xc,1e-7,400)
            fc=torch.cat([uc]+([xc] if sk0 is not None else [])+[torch.ones(len(xc),1,dtype=xc.dtype)],1).double()
            ft=torch.cat([ut]+([xt] if sk0 is not None else [])+[torch.ones(len(xt),1,dtype=xt.dtype)],1).double()
            lam=1e-6*torch.eye(fc.shape[1],dtype=torch.float64)
            w=torch.linalg.solve(fc.T@fc+lam,fc.T@yc.double())
            after=float(rmse_raw((ft@w).to(yt.dtype),yt,stats))
        records.append({'die':seed,'raw':before,'readout_refit_raw':after})
        print(f"die={seed} raw={before:.4f} L1={after:.4f}",flush=True)
        with torch.no_grad():
            m.u.weight.copy_(u0); m.readout.weight.copy_(r0); m.readout.bias.copy_(rb0)
            if sk0 is not None: m.skip_layer.weight.copy_(sk0)
            m.clear_die()
    raw=[z['raw'] for z in records]; fit=[z['readout_refit_raw'] for z in records]
    return {'checkpoint':checkpoint,'sigma':sigma,'ncal':ncal,'dies':dies,'nominal_raw':nominal,
            'L0':{'mean':sum(raw)/len(raw),'worst':max(raw),'codes':0,'bits':0},
            'L1_continuous':{'mean':sum(fit)/len(fit),'worst':max(fit),'codes':n+1+(xt.shape[1] if sk0 is not None else 0),'bits':None},
            'per_die':records,'scope':'measured L0/L1 only; no claims for L2-L4'}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--sigma',type=float,required=True)
    p.add_argument('--dies',type=int,default=10); p.add_argument('--ncal',type=int,default=256)
    p.add_argument('--output'); a=p.parse_args()
    out=run(a.checkpoint,a.sigma,a.dies,a.ncal)
    path=a.output or f"runs/calib/{os.path.basename(a.checkpoint).replace('.pt','')}_s{a.sigma}.json"
    with open(path,'w') as f: json.dump(out,f,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!='per_die'},indent=2))
