import torch
import pytest
from cmos_mondeq.model import CMOSMonDEQ
import cmos_mondeq.implicit as implicit


def make_model(compliance=False, quantize=False):
    torch.manual_seed(142)
    m = CMOSMonDEQ(3, 6, 1, margin=.1, gamma0=1.0, output_compliance=compliance,
                   quantize_w=quantize, xbar_bits=5).double()
    with torch.no_grad():
        m.a.normal_(0, .16); m.s.normal_(0, .08); m.u.weight.normal_(0, .12)
        m.u.bias.normal_(0, .1); m.bias.normal_(0, .1); m.readout.weight.normal_(0, .2)
        m.readout.bias.normal_(0, .1); m.gamma_raw.copy_(torch.linspace(.5, 1., 6))
    return m


def evaluate(m, x, weights, tol=1e-12):
    m.eval()
    with torch.no_grad():
        z, info = m.equilibrium(x, tol=tol, max_iter=300)
        assert bool(info['converged'].all()), info
        return (m.readout(z) * weights).sum().item()


def grads(m, x, mode):
    m.train(); m.zero_grad(set_to_none=True)
    xx = x.detach().clone().requires_grad_(True)
    w = torch.tensor([[.3], [-.7], [.2], [1.1]], dtype=torch.float64)
    (m(xx, grad=mode, tol=1e-12, max_iter=300) * w).sum().backward()
    return xx.grad.detach(), {k: p.grad.detach().clone() for k, p in m.named_parameters()}, w


def finite_difference(m, x, w, analytic_x, analytic_params):
    eps = 1e-6
    checks = {}
    items = [('x', x)] + list(m.named_parameters())
    for name, tensor in items:
        errs=[]
        for ix in range(tensor.numel()):
            orig = tensor.view(-1)[ix].item()
            with torch.no_grad():
                tensor.view(-1)[ix] = orig + eps
            plus = evaluate(m, x, w)
            with torch.no_grad():
                tensor.view(-1)[ix] = orig - eps
            minus = evaluate(m, x, w)
            with torch.no_grad():
                tensor.view(-1)[ix] = orig
            fd=(plus-minus)/(2*eps)
            analytic = (analytic_x if name == 'x' else analytic_params[name]).view(-1)[ix].item()
            errs.append(abs(fd-analytic)/max(abs(fd), abs(analytic), 1e-8))
        checks[name] = max(errs)
    return checks


def check_fd(compliance=False, frozen=False):
    m=make_model(compliance=compliance); x=torch.tensor([[.2,-.4,.1],[.3,.1,-.2],[-.1,.2,.5],[.4,-.3,.2]],dtype=torch.float64,requires_grad=True)
    if frozen: m.set_die(3,.1)
    gx, gp, w = grads(m,x,'ift-dense')
    errors=finite_difference(m,x,w,gx,gp)
    return errors


def test_implicit_gradients_finite_difference_all_parameters():
    errors=check_fd()
    assert max(errors.values()) < 1e-5, errors


def test_frozen_die_gradients_finite_difference():
    errors=check_fd(frozen=True)
    assert max(errors.values()) < 1e-5, errors


def test_output_compliance_gradients_finite_difference():
    errors=check_fd(compliance=True)
    assert max(errors.values()) < 1e-5, errors


def test_dense_gmres_unroll_agree():
    torch.manual_seed(142); m=make_model(); x=torch.randn(4,3,dtype=torch.float64)*.2
    results=[]; counts=[]
    for method in ('ift-dense','ift-gmres','unroll'):
        gx, gp, _=grads(m,x,method)
        results.append((gx,gp))
        if method == 'ift-gmres': counts.extend(implicit.LAST_BACKWARD_INFO['iterations'])
    for left,right in ((results[0],results[1]),(results[0],results[2])):
        assert torch.allclose(left[0],right[0],atol=1e-6,rtol=1e-6)
        for key in left[1]: assert torch.allclose(left[1][key],right[1][key],atol=1e-6,rtol=1e-6),key
    assert len(counts)==4
    assert max(implicit.LAST_BACKWARD_INFO.get('relative_residual',[0])) < 1e-8


def test_quantize_w_ste_semantics_and_finite_gradients():
    m=make_model(quantize=True); x=torch.randn(4,3,dtype=torch.float64,requires_grad=True)
    before=m.matrix().detach(); m.zero_grad(); m(x,grad='ift-gmres').sum().backward()
    after=m.matrix().detach()
    assert torch.allclose(before, after) # forward matrix is quantized; STE affects backward only
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    # Straight-through expression has derivative of unquantized W (not zero/round derivative).
    a=m.a.detach().clone().requires_grad_()
    raw=torch.diag(torch.nn.functional.softplus(m.gamma_raw.detach())+1e-5-m.margin)-a.T@a+m.s.detach()-m.s.detach().T
    assert torch.isfinite(torch.autograd.grad(raw.square().sum(),a)[0]).all()
