import torch
import math
from cmos_mondeq.model import CMOSMonDEQ
from cmos_mondeq.yield_bound import phi, yield_margin, variance_profile, empirical_yield, _certified_rho, truncation_threshold


def test_variance_profile_and_gradient():
    m = CMOSMonDEQ(2, hidden_dim=4, margin=.2)
    p = phi(m, .05, .05, kind='bernstein', smooth_tau=.01)
    assert torch.isfinite(p) and p >= 0
    p.backward()
    assert m.gamma_raw.grad is not None and torch.isfinite(m.gamma_raw.grad).all()
    assert m.a.grad is not None and torch.isfinite(m.a.grad).all()


def test_empirical_restores_die_and_stable_yield():
    m = CMOSMonDEQ(2, hidden_dim=3, margin=2.)
    before = m._die.clone()
    cert = yield_margin(m, .02, .01)
    assert cert > 0
    result = empirical_yield(m, .02, 200, seed0=100)
    assert result['yield'] >= .99
    assert torch.equal(before, m._die)


def test_bound_order_and_worstcase_absolute_matrix():
    n = 128
    m = CMOSMonDEQ(2, hidden_dim=n, margin=.3, gamma0=.01)
    with torch.no_grad():
        m.a.copy_(torch.randn_like(m.a) * (.3 / n**.5))
        m.s.copy_(torch.randn_like(m.s) * (.3 / n**.5))
    # In this diffuse-weight, leak-light regime, worst-case dominates Bernstein;
    # at this large mismatch the Taylor remainder dominates Bernstein.
    bern = phi(m, .5, .01, kind='bernstein')
    taylor = phi(m, .5, .01, kind='gaussian_taylor')
    worst = phi(m, .5, .01, kind='worstcase_spectral')
    assert worst >= bern
    assert bern <= taylor


def test_certified_implies_empirical_yield_on_small_models():
    for seed in range(3):
        torch.manual_seed(seed)
        m = CMOSMonDEQ(2, hidden_dim=3, margin=3.)
        margin = yield_margin(m, .01, .05, kind='bernstein')
        assert margin > 0
        measured = empirical_yield(m, .01, 2000, seed0=seed*3000)['yield']
        assert measured >= .95


def test_variance_profile_shape():
    m = CMOSMonDEQ(2, hidden_dim=4, margin=.2)
    v = variance_profile(m, .1)
    assert v.shape == (4, 4) and (v >= 0).all()


def test_split_surrogate_gradients_and_certificate():
    torch.manual_seed(17)
    m = CMOSMonDEQ(2, hidden_dim=4, margin=4.)
    surrogate = phi(m, .01, .05, kind='split', smooth_tau=.01)
    assert torch.isfinite(surrogate)
    exact_split = phi(m, .01, .05, kind='split')
    bernstein = phi(m, .01, .05, kind='bernstein')
    assert exact_split <= bernstein
    surrogate.backward()
    assert m.gamma_raw.grad is not None and torch.isfinite(m.gamma_raw.grad).all()
    assert m.a.grad is not None and torch.isfinite(m.a.grad).all()
    margin = yield_margin(m, .01, .05, kind='split')
    assert margin > 0
    measured = empirical_yield(m, .01, 1500, seed0=410)['yield']
    assert measured >= .95



def test_split2_is_no_looser_and_certifies_empirical_yield():
    for seed in range(2):
        torch.manual_seed(120+seed)
        m=CMOSMonDEQ(2,hidden_dim=3,margin=5.)
        split=phi(m,.01,.05,kind='split')
        split2=phi(m,.01,.05,kind='split2')
        assert split2 <= split + 1e-6
        assert yield_margin(m,.01,.05,kind='split2') > 0
        measured=empirical_yield(m,.01,4000,seed0=8000+seed*5000)['yield']
        assert measured >= .95


def test_split2_certified_moment_radius_is_tight_and_below_b_over_three():
    for sigma in (.069,.116,.2):
        T=truncation_threshold(32,.01)
        rho,b,_,upper,lower=_certified_rho(sigma,T)
        assert rho < b/3
        assert all(lo <= hi for lo,hi in zip(lower,upper))
        assert len(upper)==38
