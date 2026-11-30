"""Monte-Carlo device mismatch evaluation for CMOSMonDEQ."""
import argparse, json
import torch
from .eval_convergence import _load
from .certificate import certificate
from .eval_convergence import _anderson


def evaluate(checkpoint, dies=20, sigma_scales=(.5,1.,2.), leak_sigma=0., split='val', threads=1, max_iter=100, tol=1e-5):
    torch.set_num_threads(threads)
    ck, model, x, y, stats = _load(checkpoint,split)
    # The hardware constraints reference specifies g mismatch sigma_gm=0.10.
    sigma_gm=.10
    out={}
    from bench.datasets import rmse_raw
    for scale in sigma_scales:
        nominal_sigma=sigma_gm*float(scale)
        model.clear_die()
        with torch.no_grad():
            uz,_=model.equilibrium(x,tol=1e-7,max_iter=400); nominal=model.predict_from_state(uz,x)
            nominal_norm=float((nominal-y).square().mean().sqrt()); nominal_raw=float(rmse_raw(nominal,y,stats))
        rows=[]
        for seed in range(dies):
            model.set_die(seed,nominal_sigma,leak_sigma)
            with torch.no_grad():
                eq,info=model.equilibrium(x,tol=1e-7,max_iter=400)
                pred=model.predict_from_state(eq,x)
                norm=float((pred-y).square().mean().sqrt()); raw=float(rmse_raw(pred,y,stats))
                cert=certificate(model)
                L=float(cert['lipschitz_upper_bound']); beta=1./max(L,1e-12)
                _,ai=_anderson(model,x,beta,tol,max_iter)
            rows.append({'seed':seed,'rmse_normalized':norm,'rmse_raw':raw,
                'structural_margin_realized':cert['structural_margin_realized'],
                'anderson_iters_mean':float(ai['n_iter'].float().mean()),'anderson_cap_hits':int(ai['cap_hit'].sum()),
                'newton_cap_hits':int(info['cap_hit'].sum()),
                'degradation_percent_normalized':100*(norm-nominal_norm)/max(nominal_norm,1e-12),
                'degradation_percent_raw':100*(raw-nominal_raw)/max(nominal_raw,1e-12)})
        def agg(key):
            vals=torch.tensor([r[key] for r in rows],dtype=torch.float64)
            return {'mean':float(vals.mean()),'std':float(vals.std(unbiased=False)),'worst':float(vals.max())}
        out[str(scale)]={'sigma_gm':nominal_sigma,'leak_sigma':leak_sigma,'nominal':{'rmse_normalized':nominal_norm,'rmse_raw':nominal_raw},
          'aggregate':{k:agg(k) for k in ('rmse_normalized','rmse_raw','structural_margin_realized','anderson_iters_mean','anderson_cap_hits','degradation_percent_normalized','degradation_percent_raw')},
          'positive_margin_fraction':sum(r['structural_margin_realized']>0 for r in rows)/len(rows),'dies':rows}
    return {'checkpoint':checkpoint,'split':split,'sigma_gm_default':sigma_gm,'results':out}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--dies',type=int,default=20); p.add_argument('--sigma-scale',nargs='+',default=['0.5,1,2']); p.add_argument('--leak-sigma',type=float,default=0.); p.add_argument('--split',choices=['val','test'],default='val'); p.add_argument('--threads',type=int,default=1); p.add_argument('--max-iter',type=int,default=100); p.add_argument('--tol',type=float,default=1e-5); p.add_argument('--json', '--json-output',dest='json_path')
    a=p.parse_args(); scales=[float(v) for token in a.sigma_scale for v in token.split(',') if v]; result=evaluate(a.checkpoint,a.dies,scales,a.leak_sigma,a.split,a.threads,a.max_iter,a.tol); text=json.dumps(result,indent=2); print(text)
    if a.json_path:
        with open(a.json_path,'w') as f:f.write(text+'\n')
if __name__=='__main__': main()
