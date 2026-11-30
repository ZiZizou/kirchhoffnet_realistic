import torch
from cmos_mondeq.model import CMOSMonDEQ
from cmos_mondeq.eval_convergence import _anderson
from cmos_mondeq.certificate import certificate


def tiny():
    torch.manual_seed(4)
    m=CMOSMonDEQ(2,hidden_dim=5,margin=.2)
    m.eval()
    return m


def test_batched_anderson_matches_individual():
    m=tiny(); m.a.data.zero_(); m.s.data.zero_(); m.margin=float(m.gamma[0].detach()); m.u.weight.data.zero_(); m.u.bias.data.zero_(); m.bias.data.fill_(.1); x=torch.randn(6,2)*.1; L=float((m.gamma.max()+torch.linalg.matrix_norm(m.matrix(),2)*(1+m.alpha)).detach()); beta=1/L
    vb,ib=_anderson(m,x,beta,1e-6,500)
    for i in range(len(x)):
        vi,ii=_anderson(m,x[i:i+1],beta,1e-6,500)
        assert torch.allclose(vb[i],vi[0],atol=2e-4,rtol=2e-4)
        assert bool(ib['cap_hit'][i]) == bool(ii['cap_hit'][0])


def test_rk4_ode_settles_to_newton_root():
    m=tiny(); x=torch.randn(3,2)*.2; root,info=m.equilibrium(x,tol=1e-6,max_iter=1000)
    assert not bool(info['cap_hit'].any())
    u=torch.zeros_like(root); dt=.01/float(m.gamma.min())
    for _ in range(5000):
        k1=m.field(u,x); k2=m.field(u+dt*k1/2,x); k3=m.field(u+dt*k2/2,x); k4=m.field(u+dt*k3,x)
        u=u+dt*(k1+2*k2+2*k3+k4)/6
        if float((u-root).abs().max()) < 1e-4: break
    assert float((u-root).abs().max()) < 1e-4


def test_zero_sigma_die_is_nominal():
    m=tiny(); x=torch.randn(4,2); nominal=m.matrix().clone(); g=m.gamma.clone()
    m.set_die(12,0.,0.)
    assert torch.equal(m.matrix(),nominal)
    assert torch.equal(m.gamma,g)
    m.clear_die()


def test_certificate_fields_present():
    m=tiny(); x=torch.randn(4,2); u,_=m.equilibrium(x)
    c=certificate(m,u,x)
    for key in ('structural_margin_realized','lipschitz_upper_bound','quantization_weyl_bound',
                'u_space_lambda_min_neg_symJ_min','u_space_lambda_min_neg_symJ_median',
                'u_space_lambda_min_neg_symJ_fraction_negative'):
        assert key in c
