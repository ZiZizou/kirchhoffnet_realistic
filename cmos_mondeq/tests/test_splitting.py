import torch
from cmos_mondeq.model import CMOSMonDEQ
from cmos_mondeq.splitting import resolvent_a, sigma, solve

def test_scalar_resolvent_matches_equation():
    torch.manual_seed(2); v=torch.randn(4,7,dtype=torch.float64); g=torch.rand(7,dtype=torch.float64)+.2
    eta=.7; alpha=.1; z=resolvent_a(v,eta,g,alpha)
    u=torch.atanh((z-alpha*torch.zeros_like(z)).clamp(-.999999,.999999)) if False else None
    # Reconstruct scalar root in u and check the defining equation directly.
    from cmos_mondeq.splitting import sigma_inverse
    u=sigma_inverse(z,alpha)
    assert torch.allclose(sigma(u,alpha)+eta*g*(u-z)-v,torch.zeros_like(v),atol=1e-12)

def make_model(skew=0.):
    torch.manual_seed(12); model=CMOSMonDEQ(3,hidden_dim=6,margin=.2,alpha=.1).double()
    with torch.no_grad():
        model.s.mul_(skew); model.gamma_raw.copy_(torch.log(torch.expm1(torch.full_like(model.gamma_raw,.8))))
    return model

def test_dr_pr_match_newton_and_gyrator():
    for skew in (.1,15.):
        model=make_model(skew); x=torch.randn(8,3,dtype=torch.float64)
        root,info=model.equilibrium(x,tol=1e-12,max_iter=100)
        assert not info['cap_hits']
        for method,eta in [('dr',.2),('pr',.02)]:
            u,stats=solve(model,x,eta,method,tol=1e-9,max_iter=3000)
            assert not stats['cap_hit'].any()
            assert (u-root).abs().max()<1e-6
