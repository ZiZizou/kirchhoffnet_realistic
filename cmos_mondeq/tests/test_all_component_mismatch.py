import torch
from cmos_mondeq.model import CMOSMonDEQ


def model():
    torch.manual_seed(12)
    return CMOSMonDEQ(2, 3, 1, margin=.1, gamma0=1., skip=True).double()


def test_zero_sigma_parity():
    m=model(); x=torch.randn(4,2,dtype=torch.float64); z=torch.randn(4,3,dtype=torch.float64)
    before=m.field(z,x),m.predict_from_state(z,x)
    m.set_die(2,0.,components=('W','leak','U','readout','skip'),offset_sigma=0.)
    after=m.field(z,x),m.predict_from_state(z,x)
    assert all(torch.equal(a,b) for a,b in zip(before,after))


def test_seed_determinism():
    x=torch.randn(4,2,dtype=torch.float64); z=torch.randn(4,3,dtype=torch.float64); m=model()
    m.set_die(22,.12,components=('W','leak','U','readout','skip'),offset_sigma=.03); y=m.predict_from_state(z,x); f=m.field(z,x)
    m.set_die(22,.12,components=('W','leak','U','readout','skip'),offset_sigma=.03)
    assert torch.equal(y,m.predict_from_state(z,x)) and torch.equal(f,m.field(z,x))


def test_component_isolation_and_clear():
    x=torch.randn(5,2,dtype=torch.float64); z=torch.randn(5,3,dtype=torch.float64); m=model()
    nominal=(m.field(z,x),m.predict_from_state(z,x))
    for component in ('W','leak','U','readout','skip'):
        m.clear_die(); m.set_die(5,.4,components=(component,))
        changed=(m.field(z,x),m.predict_from_state(z,x))
        index=0 if component in ('W','leak','U') else 1
        assert not torch.allclose(nominal[index],changed[index])
        other=1-index
        assert torch.equal(nominal[other],changed[other])
    m.clear_die(); assert torch.equal(nominal[0],m.field(z,x)) and torch.equal(nominal[1],m.predict_from_state(z,x))


def test_old_set_die_signature_is_w_plus_leak():
    m=model(); x=torch.randn(4,2,dtype=torch.float64); z=torch.randn(4,3,dtype=torch.float64)
    m.set_die(4,.2,.15)
    assert m._die.shape==(3,3) and m._leak_die.shape==(3,)
    assert m._u_die is None and m._readout_die is None and m._skip_die is None and m._offset_die is None
    assert m._die_seed==4


def test_all_component_frozen_die_implicit_gradient_fd():
    m=model(); x=torch.tensor([[.2,-.3],[.1,.4]],dtype=torch.float64); m.set_die(18,.08,components=('W','leak','U','readout','skip'),offset_sigma=.02)
    weights=torch.tensor([[.3],[-.7]],dtype=torch.float64)
    m.train(); pred=m(x,grad='ift-dense',tol=1e-12,max_iter=300); (pred*weights).sum().backward()
    checks=[(m.u.weight,(0,0)),(m.gamma_raw,(1,)),(m.readout.weight,(0,1)),(m.skip_layer.weight,(0,1))]
    eps=1e-6
    def value():
        m.eval()
        with torch.no_grad():
            z,info=m.equilibrium(x,tol=1e-12,max_iter=300); assert info['converged'].all()
            return float((m.predict_from_state(z,x)*weights).sum())
    for p,ix in checks:
        analytic=p.grad[ix].item(); old=p.data[ix].item(); p.data[ix]=old+eps; plus=value(); p.data[ix]=old-eps; minus=value(); p.data[ix]=old
        fd=(plus-minus)/(2*eps)
        assert abs(fd-analytic)/max(abs(fd),abs(analytic),1e-8)<2e-5,(fd,analytic)
