"""Structural and pointwise (explicitly empirical) certificate diagnostics."""
import torch

def parameter_count(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)

def certificate(model,u=None,x=None,mismatch_samples=0,compliance_rho=0.):
    with torch.no_grad():
        W=model.matrix(); gamma=model.gamma; M=torch.diag(gamma)-model.s_max*(W+W.T)/2
        structural=float(torch.linalg.eigvalsh((M+M.T)/2).min())
        nominal_raw=torch.diag(torch.nn.functional.softplus(model.gamma_raw)+1e-5)-model.a.T@model.a+model.s-model.s.T
        W_nom=nominal_raw/model.s_max
        qerr=float(torch.linalg.matrix_norm(W-W_nom,2))
        weyl=structural-model.s_max*qerr
        result={'lambda_min_certificate':structural,'structural_margin_realized':structural,'construction_margin':model.margin,'quantization_mismatch_weyl_lower_bound':weyl,'lipschitz_upper_bound':float(model.gamma.max()+torch.linalg.matrix_norm(W,2)*(1+model.alpha)),'mismatch_yield':None,'compliance_rho_heuristic':float(compliance_rho)}
    if mismatch_samples:
        old=model._die.clone(); oldl=model._leak_die.clone(); vals=[]
        for seed in range(mismatch_samples):
            model.set_die(seed,model.mismatch_sigma,model.leak_mismatch_sigma)
            with torch.no_grad():
                w=model.matrix(); mm=torch.diag(model.gamma)-model.s_max*(w+w.T)/2; vals.append(float(torch.linalg.eigvalsh(mm).min()))
        model._die=old; model._leak_die=oldl
        result['mismatch_yield']=sum(v>0 for v in vals)/len(vals); result['mismatch_margin_samples']=vals
    if u is not None:
        if x is None: raise ValueError('actual x is required for equilibrium Jacobian diagnostics')
        vals=[]
        for i in range(u.reshape(-1,u.shape[-1]).shape[0]):
            ui=u.reshape(-1,model.n)[i].detach().requires_grad_(True); xi=x.reshape(-1,x.shape[-1])[i:i+1]
            ji=torch.autograd.functional.jacobian(lambda q:model.field(q[None,:],xi)[0],ui,vectorize=True)
            vals.append(float(torch.linalg.eigvalsh(-(ji+ji.T)/2).min()))
        result['u_space_lambda_min_neg_symJ_per_sample']=vals
        result['u_space_lambda_min_neg_symJ_mean']=sum(vals)/len(vals)
    if model.output_compliance: result['compliance_z_certificate_fraction']=None if u is None else sum(v>=model.margin-1e-6 for v in result['u_space_lambda_min_neg_symJ_per_sample'])/len(vals)
    return result
