"""Monte Carlo check of mismatch-yield bounds; run from repository root."""
import json, math, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cmos_mondeq.model import CMOSMonDEQ
from cmos_mondeq.yield_bound import (phi, yield_margin, nominal_operator,
    truncation_threshold, _trunc_lognormal, _bernstein_components)

ROOT=os.path.dirname(__file__)
OUT=os.path.join(ROOT,'verify_rmt_bound_v2.json')
PNG=os.path.join(ROOT,'verify_rmt_bound_v2.png')
FAST='--fast' in sys.argv
DRAWS=2000 if FAST else 5000
SIGMAS=[.069,.116,.2] if FAST else [.069,.116,.15,.20]
DELTAS=[.01] if FAST else [.05,.01]
THREADS=min(8,torch.get_num_threads())
torch.set_num_threads(THREADS)
torch.manual_seed(23917)

def sample_stats(model, sigma, delta, batch=256):
    """Batched independent full W/leak lognormal dies; return arrays of stats."""
    from cmos_mondeq.yield_bound import _nominal
    w,g=_nominal(model); n=model.n; s=model.s_max
    vals=[]; norm_center=[]; norm_nom=[]; diag_def=[]; off_def=[]
    T=truncation_threshold(n,delta)
    mt,_,_=_trunc_lognormal(sigma,T,w)
    ml,_,_=_trunc_lognormal(sigma,T,g)
    center=torch.diag(g*ml)-s*(w*mt+(w*mt).T)/2
    base=nominal_operator(model)
    with torch.no_grad():
        for start in range(0,DRAWS,batch):
            b=min(batch,DRAWS-start)
            xi=torch.randn((b,n,n),dtype=w.dtype)
            eta=torch.randn((b,n),dtype=g.dtype)
            wt=w[None,:,:]*torch.exp(sigma*xi)
            gt=g[None,:]*torch.exp(sigma*eta)
            mats=torch.diag_embed(gt)-s*(wt+wt.transpose(1,2))/2
            mean=torch.diag(g*math.exp(sigma*sigma/2))-s*math.exp(sigma*sigma/2)*(w+w.T)/2
            perturb=mats-mean
            d=torch.diagonal(perturb,dim1=1,dim2=2)
            o=perturb-torch.diag_embed(d)
            diag_def.append((-d.min(1).values).cpu())
            off_def.append(torch.linalg.eigvalsh(-o)[:,-1].cpu())
            eig=torch.linalg.eigvalsh(mats)
            vals.append(eig[:,0].cpu())
            ec=torch.linalg.eigvalsh(mats-center)
            en=torch.linalg.eigvalsh(mats-base)
            norm_center.append(ec.abs().amax(1).cpu())
            norm_nom.append(en.abs().amax(1).cpu())
    return (torch.cat(vals).numpy(),torch.cat(norm_center).numpy(),torch.cat(norm_nom).numpy(),
            torch.cat(diag_def).numpy(),torch.cat(off_def).numpy())

def model_record(model, label, group, meta):
    out=[]
    w,g=(None,None)
    from cmos_mondeq.yield_bound import _nominal
    w,g=_nominal(model); mbase=nominal_operator(model)
    lmin=float(torch.linalg.eigvalsh(mbase).min())
    for sig in SIGMAS:
        for delta in DELTAS:
            eig,nc,nnorm,qdiag_samples,qoff_samples=sample_stats(model,sig,delta)
            qidx=1-delta
            T=truncation_threshold(model.n,delta)
            # Bounds are each tagged by the random quantity they bound.
            t,bias,center,Tc,v,L=_bernstein_components(model,sig,delta,sig)
            from cmos_mondeq.yield_bound import _split_components, _split2_components
            split_bound,split_mean,split_parts=_split_components(model,sig,delta,sig)
            split2_bound,split2_mean,split2_parts=_split2_components(model,sig,delta,sig)
            split2_margin=float(torch.linalg.eigvalsh(split2_mean).min()-split2_bound)
            split2=float(torch.linalg.eigvalsh(mbase).min()-torch.linalg.eigvalsh(split2_mean).min()+split2_bound)
            split_margin=float(torch.linalg.eigvalsh(split_mean).min()-split_bound)
            split=float(torch.linalg.eigvalsh(mbase).min()-torch.linalg.eigvalsh(split_mean).min()+split_bound)
            vals={
                'split_nominal':split,
                'split_perturbation_bound':float(split_bound),
                'split_diag_bound':float(split_parts[0]),
                'split_offdiag_bound':float(split_parts[1]),
                'split2_nominal':split2,
                'split2_perturbation_bound':float(split2_bound),
                'split2_diag_bound':float(split2_parts[0]),
                'split2_offdiag_bound':float(split2_parts[1]),
                'bernstein_centered':float(t),
                'bernstein_nominal':float(phi(model,sig,delta,kind='bernstein')),
                'gaussian_taylor_nominal':float(phi(model,sig,delta,kind='gaussian_taylor')),
                'worstcase_spectral_nominal':float(phi(model,sig,delta,kind='worstcase_spectral')),
                'worstcase_frobenius_nominal':float(phi(model,sig,delta,kind='worstcase_frobenius')),
                'proxy_centered':float(phi(model,sig,delta,kind='proxy')),
                'bvh_proxy_centered_unverified':float(phi(model,sig,delta,kind='bvh')),
            }
            qcenter=float(np.quantile(nc,qidx)); qnom=float(np.quantile(nnorm,qidx))
            emp_y=float((eig>0).mean()); qmargin=float(np.quantile(eig,delta))
            cert=float(torch.linalg.eigvalsh(center).min())>float(t)
            out.append({'group':group,'label':label,'n':model.n,'margin':meta.get('margin'),
              'checkpoint':meta.get('checkpoint'),'sigma':sig,'leak_sigma':sig,'delta':delta,
              'draws':DRAWS,'T':T,'empirical_q_1_minus_delta_norm_centered':qcenter,
              'empirical_q_1_minus_delta_norm_nominal':qnom,
              'empirical_q_1_minus_delta_diag_deficit':float(np.quantile(qdiag_samples,qidx)),
              'empirical_q_1_minus_delta_offdiag_deficit':float(np.quantile(qoff_samples,qidx)),
              'bounds':vals,
              'ratios_centered':{k:(v/qcenter if qcenter else None) for k,v in vals.items() if k.endswith('centered') or 'unverified' in k},
              'ratios_nominal':{k:(v/qnom if qnom else None) for k,v in vals.items() if k.endswith('nominal') and k!='bernstein_nominal'},
              'certified_split':bool(split_margin>0),'certified_split2':bool(split2_margin>0),'certified_bernstein':bool(cert),'empirical_yield':emp_y,
              'certified_split2_empirical_consistent':bool((split2_margin<=0) or emp_y >= 1-delta-3*math.sqrt(max(emp_y*(1-emp_y),1/DRAWS)/DRAWS)),
              'split2_margin_direct':split2_margin,
              'split2_to_empirical_deficit_ratio':float(split2_bound)/(float(np.quantile(qdiag_samples+qoff_samples,qidx)) or 1e-30),
              'split2_diag_to_empirical_diag_ratio':float(split2_parts[0])/(float(np.quantile(qdiag_samples,qidx)) or 1e-30),
              'split2_offdiag_to_empirical_offdiag_ratio':float(split2_parts[1])/(float(np.quantile(qoff_samples,qidx)) or 1e-30),
              'certified_split_empirical_consistent':bool((split_margin<=0) or emp_y >= 1-delta-3*math.sqrt(max(emp_y*(1-emp_y),1/DRAWS)/DRAWS)),
              'certified_split_empirical_consistent_strict':bool((split_margin<=0) or emp_y >= 1-delta),
              'certified_split2_empirical_consistent_strict':bool((split2_margin<=0) or emp_y >= 1-delta),
              'split_margin_direct':split_margin,
              'empirical_q_1_minus_delta_split_sum':float(np.quantile(qdiag_samples+qoff_samples,qidx)),
              'split_to_empirical_deficit_ratio':float(split_bound)/(float(np.quantile(qdiag_samples+qoff_samples,qidx)) or 1e-30),
              'split_diag_to_empirical_diag_ratio':float(split_parts[0])/(float(np.quantile(qdiag_samples,qidx)) or 1e-30),
              'split_offdiag_to_empirical_offdiag_ratio':float(split_parts[1])/(float(np.quantile(qoff_samples,qidx)) or 1e-30),
              'empirical_q_delta_lambda_min':qmargin,'lambda_min_nominal':lmin,
              'certified_margin_direct':float(torch.linalg.eigvalsh(center).min()-t)})
    return out


def save_records(records):
    payload={'description':'Die-level Monte Carlo; bernstein_centered bounds ||Mtilde-Mbar_T||, other *_nominal bounds ||Mtilde-M||; bvh is unverified proxy.',
      'draws_per_setting':DRAWS,'sigmas':SIGMAS,'deltas':DELTAS,'threads':THREADS,
      'random_model_protocol':'CMOSMonDEQ(input_dim=4, hidden_dim=n, margin=m), a,s redrawn iid Normal(0,0.3/sqrt(n)); gamma reset to 1 via gamma_raw; other parameters default.',
      'records':records}
    with open(OUT,'w') as f: json.dump(payload,f,indent=2)

def main():
    # Rebuild every record because the split columns and diagnostics are new.
    records=[]
    completed=set()
    for n in ((16,32,64) if FAST else (16,32,64,128)):
        for margin in ((.1,) if FAST else (.02,.1,.35)):
            label=f'random_n{n}_m{margin:g}'
            if label in completed: continue
            # Own parameterization; scale A,S above default and set gamma O(1).
            m=CMOSMonDEQ(4,hidden_dim=n,margin=margin,gamma0=1.)
            with torch.no_grad():
                m.a.copy_(torch.randn_like(m.a)*(.3/math.sqrt(n)))
                m.s.copy_(torch.randn_like(m.s)*(.3/math.sqrt(n)))
                m.gamma_raw.fill_(math.log(math.expm1(1.)))
            records.extend(model_record(m,f'random_n{n}_m{margin:g}','random',{'margin':margin}))
            save_records(records)
            del m
    for n in (16,32,64):
        for margin in ((.2,) if FAST else (.1,.2,.35)):
            label=f'lowleak_n{n}_m{margin:g}'
            m=CMOSMonDEQ(4,hidden_dim=n,margin=margin,gamma0=1.)
            with torch.no_grad():
                m.a.copy_(torch.randn_like(m.a)*(.3/math.sqrt(n)))
                m.s.copy_(torch.randn_like(m.s)*(.3/math.sqrt(n)))
                m.gamma_raw.copy_(torch.log(torch.expm1(torch.full_like(m.gamma_raw, margin+1e-3))))
            records.extend(model_record(m,label,'low_leak',{'margin':margin}))
            save_records(records)
            del m
    for name in ('m025_s116','m025_s069','m025_s035','m015_s069'):
        if name in completed: continue
        path=f'runs/allmm/{name}.pt'
        ck=torch.load(path,map_location='cpu',weights_only=False)
        m=CMOSMonDEQ(**ck['model_config'])
        state={k:v for k,v in ck['model'].items() if k not in {'_die','_leak_die'}}
        m.load_state_dict(state,strict=False); m.clear_die(); m.eval()
        records.extend(model_record(m,name,'checkpoint',{'margin':m.margin,'checkpoint':path}))
        save_records(records)
        del m
    payload={'description':'Die-level Monte Carlo; bernstein_centered bounds ||Mtilde-Mbar_T||, other *_nominal bounds ||Mtilde-M||; bvh is unverified proxy.',
      'draws_per_setting':DRAWS,'sigmas':SIGMAS,'deltas':DELTAS,'threads':THREADS,
      'random_model_protocol':'CMOSMonDEQ(input_dim=4, hidden_dim=n, margin=m), a,s redrawn iid Normal(0,0.3/sqrt(n)); gamma reset to 1 via gamma_raw; other parameters default.',
      'records':records}
    with open(OUT,'w') as f: json.dump(payload,f,indent=2)
    # Ratios by n, kind and random-model grid. Median across margins, sigma and delta.
    kinds=[('split_nominal','ratios_nominal'),('split2_nominal','ratios_nominal'),('bernstein_centered','ratios_centered'),('proxy_centered','ratios_centered'),
      ('bvh_proxy_centered_unverified','ratios_centered'),('gaussian_taylor_nominal','ratios_nominal'),
      ('worstcase_spectral_nominal','ratios_nominal'),('worstcase_frobenius_nominal','ratios_nominal')]
    fig,ax=plt.subplots(1,2,figsize=(13,4.8))
    for k,field in kinds:
        xs=[]; ys=[]
        for n in (16,32,64,128):
            rr=[r[field].get(k) for r in records if r['group']=='random' and r['n']==n and r[field].get(k) is not None]
            xs.append(n); ys.append(float(np.median(rr)))
        ax[0].plot(xs,ys,marker='o',label=k)
    ax[0].set(xscale='log',yscale='log',xlabel='hidden dimension n',ylabel='bound / empirical centered quantile',title='Perturbation-bound ratios')
    ax[0].legend(fontsize=7); ax[0].grid(True,which='both',alpha=.3)
    for group,marker in [('random','o'),('checkpoint','s')]:
        rr=[r for r in records if r['group']==group]
        ax[1].scatter([r['certified_margin_direct'] for r in rr],[r['empirical_yield'] for r in rr],s=14,alpha=.55,marker=marker,label=group)
    ax[1].axvline(0,color='k',lw=1); ax[1].axhline(.95,color='r',ls='--',lw=1)
    ax[1].set(xlabel='Bernstein certified margin',ylabel='empirical yield (5000 dies)',title='Certified margin vs yield',ylim=(-.03,1.03))
    ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(PNG,dpi=180)
    print(json.dumps({'json':OUT,'png':PNG,'n_records':len(records),'draws_per_setting':DRAWS}))

def plot_existing():
    with open(OUT) as f: records=json.load(f)['records']
    kinds=[('split_nominal','ratios_nominal'),('split2_nominal','ratios_nominal'),('bernstein_centered','ratios_centered'),('proxy_centered','ratios_centered'),
      ('bvh_proxy_centered_unverified','ratios_centered'),('gaussian_taylor_nominal','ratios_nominal'),
      ('worstcase_spectral_nominal','ratios_nominal'),('worstcase_frobenius_nominal','ratios_nominal')]
    fig,ax=plt.subplots(1,2,figsize=(13,4.8))
    for k,field in kinds:
        xs=[]; ys=[]
        for n in (16,32,64,128):
            rr=[r[field].get(k) for r in records if r['group']=='random' and r['n']==n and r[field].get(k) is not None]
            xs.append(n); ys.append(float(np.median(rr)))
        ax[0].plot(xs,ys,marker='o',label=k)
    ax[0].set(xscale='log',yscale='log',xlabel='hidden dimension n',ylabel='bound / empirical quantile',title='Perturbation-bound ratios (centered and nominal)')
    ax[0].legend(fontsize=6); ax[0].grid(True,which='both',alpha=.3)
    for group,marker in [('random','o'),('checkpoint','s')]:
        rr=[r for r in records if r['group']==group]
        ax[1].scatter([r['certified_margin_direct'] for r in rr],[r['empirical_yield'] for r in rr],s=14,alpha=.55,marker=marker,label=group)
    ax[1].axvline(0,color='k',lw=1); ax[1].axhline(.95,color='r',ls='--',lw=1)
    ax[1].set(xlabel='Bernstein certified margin',ylabel='empirical yield (5000 dies)',title='Certified margin vs yield',ylim=(-.03,1.03))
    ax[1].legend(); ax[1].grid(alpha=.3); fig.tight_layout(); fig.savefig(PNG,dpi=180)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--plot-only': plot_existing()
    else: main()
