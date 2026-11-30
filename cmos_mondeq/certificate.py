"""Numerical margin, mismatch-yield and compliance diagnostics."""
import torch

def certificate(model, u=None, mismatch_samples=128, compliance_rho=0.):
    W=model.matrix().detach(); gamma=model.gamma.detach(); M=torch.diag(gamma)-model.s_max*(W+W.T)/2
    eig=torch.linalg.eigvalsh(M); margin=eig[0].item()
    bound=model.margin
    sigma=model.mismatch_sigma
    if sigma:
        # Monte Carlo only: lognormal mismatch has unbounded support.
        vals=[]
        for _ in range(mismatch_samples):
            dW=W*torch.exp(torch.randn_like(W)*sigma)
            vals.append(torch.linalg.eigvalsh(torch.diag(gamma)-model.s_max*(dW+dW.T)/2)[0].item())
        yield_rate=sum(v>0 for v in vals)/len(vals)
    else: yield_rate=1.
    empirical=None
    if u is not None:
        q=u.detach().requires_grad_(True)
        J=torch.autograd.functional.jacobian(lambda v:model.field(v,torch.zeros(*v.shape[:-1],model.u.in_features,device=v.device,dtype=v.dtype)),q)
        empirical=torch.linalg.eigvalsh(-(J.reshape(q.numel(),q.numel())+J.reshape(q.numel(),q.numel()).T)/2)[0].item()
    return {'lambda_min_certificate':margin,'construction_margin':bound,'mismatch_weyl_bound':margin-(torch.linalg.matrix_norm(W,2)*(torch.exp(torch.tensor(sigma*3.,device=W.device))-1).item() if sigma else 0.),'mismatch_yield':yield_rate,'compliance_rho_estimate':float(compliance_rho),'equilibrium_lambda_min_neg_symJ':empirical}

def parameter_count(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)
