import torch
from cmos_mondeq.model import CMOSMonDEQ, PassiveEdgeDEQ
from cmos_mondeq.certificate import certificate,parameter_count

def test_margin_and_param_count():
 m=CMOSMonDEQ(2,8); assert certificate(m)['lambda_min_certificate']>=m.margin-1e-5; assert parameter_count(m)>0

def test_unique_equilibrium_random_starts():
 torch.manual_seed(3); m=CMOSMonDEQ(2,5).double(); x=torch.randn(1,2,dtype=torch.double); W=m.matrix(); c=m.u(x)+m.bias
 vals=[]
 for _ in range(20):
  u=torch.randn(1,5,dtype=torch.double)
  for i in range(1000): u=u+.08*m.field(u,x)
  vals.append(u)
 assert max((v-vals[0]).norm().item() for v in vals)<1e-5

def test_lyapunov_decreases():
 m=CMOSMonDEQ(1,3).double(); x=torch.zeros(1,1,dtype=torch.double); u=torch.randn(1,3,dtype=torch.double); us=torch.zeros_like(u)
 for _ in range(500): us=us+.03*m.field(us,x)
 def V(v): return sum(torch.trapezoid((m.sigma(torch.linspace(us[0,i],v[0,i],101))-m.sigma(us[0,i])),torch.linspace(us[0,i],v[0,i],101)).abs() for i in range(3))
 old=V(u)
 for _ in range(100): u=u+.01*m.field(u,x); new=V(u); assert new<=old+1e-9; old=new

def test_gyrator_indefinite_jacobian_stable():
 # W skew; nonlinear heterogeneous slopes produce non-skew Jacobian, ODE still converges.
 W=torch.tensor([[0.,3.],[-3.,0.]],dtype=torch.double); gamma=1.0
 u=torch.tensor([[2.,0.]],dtype=torch.double); slopes=1-torch.tanh(u)**2
 J=-gamma*torch.eye(2,dtype=torch.double)+W@torch.diag(slopes[0]); assert torch.linalg.eigvalsh((J+J.T)/2).min()<0
 # Direct system stability follows Lyapunov identity; integrate and verify convergence.
 c=torch.zeros_like(u)
 for _ in range(4000): u=u+.005*(-gamma*u+torch.tanh(u)@W.T+c)
 assert u.norm()<1e-5

def test_implicit_solver_toy():
 from cmos_mondeq.implicit import implicit_equilibrium
 a=torch.tensor(.4,dtype=torch.double,requires_grad=True); x=torch.tensor([.2],dtype=torch.double,requires_grad=True); us=(x/(1-a)).detach()
 out=implicit_equilibrium(lambda u,x,a:(a*u+x-u),x,us,(a,)); out.sum().backward()
 assert abs(x.grad.item()-1/(1-a.item()))<1e-8
 assert abs(a.grad.item()-x.item()/(1-a.item())**2)<1e-8

def test_passive_edge_available(): assert isinstance(PassiveEdgeDEQ(2,4),PassiveEdgeDEQ)

def test_batched_solver_matches_independent_solves():
 from cmos_mondeq.solver import anderson
 torch.manual_seed(7); a=torch.tensor([.2,.6,.85],dtype=torch.float64); c=torch.tensor([1.,-2.,.5],dtype=torch.float64)
 f=lambda z:(-z+a[:,None]*z.tanh()+c[:,None])
 bat,info=anderson(f,torch.zeros(3,1,dtype=torch.float64),beta=.2,tol=1e-10,max_iter=200)
 singles=[anderson(lambda z,aa=aa,cc=cc:-z+aa*z.tanh()+cc,torch.zeros(1,1,dtype=torch.float64),beta=.2,tol=1e-10,max_iter=200)[0].item() for aa,cc in zip(a,c)]
 assert torch.allclose(bat[:,0],torch.tensor(singles,dtype=torch.float64),atol=1e-8); assert info['cap_hits']==0

def test_ift_dense_matches_gmres_and_has_all_parameter_gradients():
 from cmos_mondeq.implicit import implicit_equilibrium
 torch.manual_seed(9); model=CMOSMonDEQ(2,3).double(); x=torch.randn(2,2,dtype=torch.float64,requires_grad=True)
 outputs=[]
 for mode in ('ift-dense','ift-gmres'):
  model.zero_grad(set_to_none=True); xx=x.detach().clone().requires_grad_(); out=model(xx,grad=mode,tol=1e-10,max_iter=300); out.square().sum().backward();
  assert xx.grad is not None and xx.grad.norm()>0
  for name,p in model.named_parameters(): assert p.grad is not None and torch.isfinite(p.grad).all(), name
  outputs.append((out.detach(),xx.grad.detach(),[p.grad.detach().clone() for p in model.parameters()]))
 assert torch.allclose(outputs[0][0],outputs[1][0],atol=1e-9)
 assert torch.allclose(outputs[0][1],outputs[1][1],atol=1e-7,rtol=1e-6)
 for a,b in zip(outputs[0][2],outputs[1][2]): assert torch.allclose(a,b,atol=1e-7,rtol=1e-6)

def test_quantization_realized_margin_and_die_determinism():
 torch.manual_seed(1); m=CMOSMonDEQ(2,4,quantize_w=True,xbar_bits=3).double(); w=m.matrix().detach(); scale=w.abs().max(); step=scale/4
 assert torch.allclose(w/step,(w/step).round(),atol=1e-8)
 assert certificate(m)['lambda_min_certificate']>0
 m.set_die(17,.1); a=m.matrix().detach(); m.set_die(17,.1); assert torch.equal(a,m.matrix().detach()); m.set_die(18,.1); assert not torch.equal(a,m.matrix().detach())

def test_zero_sigma_die_and_compliance_off_parity():
 torch.manual_seed(2); m=CMOSMonDEQ(2,4).double(); x=torch.randn(2,2,dtype=torch.float64); u=torch.randn(2,4,dtype=torch.float64); f=m.field(u,x).detach(); m.set_die(2,0,0); assert torch.equal(f,m.field(u,x).detach()); m.clear_die(); assert torch.equal(f,m.field(u,x).detach())

def test_structural_certificate_knob_combinations():
 for rank in (None, 2):
  for readout in ('u','z','uz'):
   for skip in (False, True):
    m=CMOSMonDEQ(4,8,margin=.05,low_rank=rank,readout=readout,skip=skip)
    assert certificate(m)['lambda_min_certificate'] >= .05-1e-5

def test_target_parameter_budget_default_architecture():
 for d,target in ((4,1069),(10,7267),(2,8088)):
  candidates=[(abs(parameter_count(CMOSMonDEQ(d,n))-target),parameter_count(CMOSMonDEQ(d,n))) for n in range(1,256)]
  count=min(candidates)[1]
  assert abs(count-target)<=.02*target, (d,target,count)
