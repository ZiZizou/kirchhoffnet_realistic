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
