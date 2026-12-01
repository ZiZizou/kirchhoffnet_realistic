#!/usr/bin/env python3
"""Task-level per-die readout recovery diagnostic (synthetic and Friedman2).
Run from the repository root with the project Python. CPU-only, deterministic.
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import torch
from cmos_mondeq.eval_convergence import _load
from bench.datasets import load, rmse_raw

@torch.no_grad()
def evaluate(checkpoint, sigmas=(None, .069, .116), dies=20, ncal=256, seed0=8100):
    ck, model, _, _, _ = _load(checkpoint, 'test')
    args = ck.get('args', {})
    data_name = args.get('dataset', 'friedman2')
    data = load(data_name)
    xt = data.get('x_test', data.get('X_test')).float()
    yt = data['y_test'].float()
    xtr = data.get('x_train', data.get('X_train')).float()
    ytr = data['y_train'].float()
    stats = data['stats']
    if data_name.lower() != 'friedman2':
        raise ValueError(f'expected Friedman2 checkpoint, got dataset={data_name!r}')
    m = min(int(ncal), len(xtr)); xc, yc = xtr[:m], ytr[:m]
    model.eval(); model.clear_die()
    u0=model.u.weight.detach().clone(); r0=model.readout.weight.detach().clone(); rb0=model.readout.bias.detach().clone()
    sk0=model.skip_layer.weight.detach().clone() if model.skip_layer is not None else None
    un, info=model.equilibrium(xt,tol=1e-6,max_iter=1000)
    if info['cap_hit'].any(): raise RuntimeError('nominal equilibrium Newton cap hit')
    nominal=float(rmse_raw(model.predict_from_state(un,xt),yt,stats))
    rows=[]
    requested = [float(args.get('mismatch_sigma', 0.0))] + [float(s) for s in sigmas if s is not None]
    for sigma in sorted(set(requested)):
        per=[]
        for k in range(dies):
            model.clear_die(); model.u.weight.copy_(u0); model.readout.weight.copy_(r0); model.readout.bias.copy_(rb0)
            if sk0 is not None: model.skip_layer.weight.copy_(sk0)
            model.set_die(seed0+k,sigma=sigma,components='W,leak,U,readout,skip')
            uc,ic=model.equilibrium(xc,tol=1e-6,max_iter=1000)
            ut,it=model.equilibrium(xt,tol=1e-6,max_iter=1000)
            if ic['cap_hit'].any() or it['cap_hit'].any():
                per.append({'die':k,'failed_equilibrium':True}); continue
            before=float(rmse_raw(model.predict_from_state(ut,xt),yt,stats))
            # Calibration ladder's L1 coordinates: state u, optional skip input, intercept.
            fc=torch.cat([uc]+([xc] if sk0 is not None else [])+[torch.ones(len(xc),1)],1).double()
            ft=torch.cat([ut]+([xt] if sk0 is not None else [])+[torch.ones(len(xt),1)],1).double()
            lam=1e-6*torch.eye(fc.shape[1],dtype=torch.float64)
            coef=torch.linalg.solve(fc.T@fc+lam,fc.T@yc.double())
            pred=(ft@coef).to(yt.dtype)
            after=float(rmse_raw(pred,yt,stats))
            # Feature first-order prediction uses the realized perturbation from nominal.
            # Per-sample parameter-linearization is evaluated at nominal equilibrium.
            # Output prediction is then the nominal readout applied to predicted delta-u;
            # this intentionally excludes the nonlinear readout/device terms.
            with torch.no_grad():
                Wnom=model.matrix().detach().clone(); gnom=model.gamma.detach().clone(); Unom=u0.new_tensor(model.u.weight)
                # Recover the nominal parameter state by temporarily removing the die.
                die, leak, ud, rd, sd = model._die,model._leak_die,model._u_die,model._readout_die,model._skip_die
                model.clear_die(); Wnom=model.matrix().detach().clone(); gnom=model.gamma.detach().clone(); Unom=model.u.weight.detach().clone()
                model._die,model._leak_die,model._u_die,model._readout_die,model._skip_die=die,leak,ud,rd,sd
                Wdie=model.matrix().detach(); gd=model.gamma.detach(); Udie=model.u.weight.detach()*ud
                dW=Wdie-Wnom; dg=gd-gnom; dU=Udie-Unom
                u_nom,_=model.equilibrium(xt,tol=1e-6,max_iter=1000) if False else (un,None)
                z_nom=model.sigma(u_nom); D=model.sigma_prime(u_nom)
                J=-torch.diag_embed(gnom.expand(len(xt),-1))+Wnom[None,:,:]*D[:,None,:]
                forcing=z_nom@dW.T + (xt@dU.T) - u_nom*dg
                lin=[]
                for j in range(len(xt)):
                    du=torch.linalg.solve(J[j],-forcing[j])
                    dz=D[j]*du
                    feat=du if model.readout_mode=='u' else (dz if model.readout_mode=='z' else torch.cat((du,dz)))
                    feat0=u_nom[j] if model.readout_mode=='u' else (z_nom[j] if model.readout_mode=='z' else torch.cat((u_nom[j],z_nom[j])))
                    dy=torch.nn.functional.linear(feat[None,:],r0,None)[0]
                    dy=dy+torch.nn.functional.linear(feat0[None,:],r0*(rd-1),None)[0]
                    if sk0 is not None: dy=dy+torch.nn.functional.linear(xt[j:j+1],sk0*(sd-1),None)[0]
                    lin.append(dy)
                predlin_delta=torch.stack(lin)
                nominal_out=[]
                for j in range(len(xt)):
                    feat0=u_nom[j] if model.readout_mode=='u' else (z_nom[j] if model.readout_mode=='z' else torch.cat((u_nom[j],z_nom[j])))
                    y0=torch.nn.functional.linear(feat0[None,:],r0,rb0)[0]
                    if sk0 is not None: y0=y0+torch.nn.functional.linear(xt[j:j+1],sk0)[0]
                    nominal_out.append(y0)
                pred_first=torch.stack(nominal_out)+predlin_delta
                pred_actual=model.predict_from_state(ut,xt)
                linerr=float((pred_actual-pred_first).square().mean().sqrt()*float(stats['y_std']))
            per.append({'die':k,'before_rmse_raw':before,'after_rmse_raw':after,'linearized_rmse_raw':linerr,
                        'fraction_excess_rmse_recovered':((before-after)/max(before-nominal,1e-12) if before>nominal else 0.0),
                        'fraction_excess_mse_recovered':((before**2-after**2)/max(before**2-nominal**2,1e-12) if before>nominal else 0.0)})
        good=[r for r in per if not r.get('failed_equilibrium')]
        rows.append({'sigma':sigma,'nominal_rmse_raw':nominal,'dies_requested':dies,'dies_valid':len(good),
          'mean_before_rmse_raw':sum(r['before_rmse_raw'] for r in good)/max(len(good),1),
          'mean_after_rmse_raw':sum(r['after_rmse_raw'] for r in good)/max(len(good),1),
          'mean_recovered_excess_rmse_fraction':sum(r['fraction_excess_rmse_recovered'] for r in good)/max(len(good),1),
          'mean_recovered_excess_mse_fraction':sum(r['fraction_excess_mse_recovered'] for r in good)/max(len(good),1),
          'mean_linearized_rmse_raw':sum(r['linearized_rmse_raw'] for r in good)/max(len(good),1), 'per_die':per})
    return {'checkpoint':checkpoint,'dataset':data_name,'train_samples':len(xtr),'calibration_samples':m,'test_samples':len(xt),'nominal_rmse_raw':nominal,'results':rows,
      'scope':'All-component frozen mismatch; per-die ridge readout refit on training prefix, test evaluation in raw units. Ridge penalty 1e-6. Linearized output is first-order feature perturbation with nominal readout and does not refit.'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',action='append'); p.add_argument('--dies',type=int,default=20); p.add_argument('--ncal',type=int,default=256); p.add_argument('--out',default='runs/theory/verify_readout_recovery.json'); p.add_argument('--threads',type=int,default=1); a=p.parse_args()
    torch.set_num_threads(min(a.threads,16)); files=a.checkpoint or sorted(glob.glob('runs/allmm/*.pt'))
    result={'experiments':[evaluate(f,dies=a.dies,ncal=a.ncal) for f in files]}
    os.makedirs(os.path.dirname(a.out),exist_ok=True)
    with open(a.out,'w') as fp: json.dump(result,fp,indent=2)
    print(json.dumps([{k:v for k,v in e.items() if k!='results'}|{'results':[{k:v for k,v in r.items() if k!='per_die'} for r in e['results']]} for e in result['experiments']],indent=2))
if __name__=='__main__': main()
