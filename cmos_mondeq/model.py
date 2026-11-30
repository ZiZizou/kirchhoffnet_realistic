import math
import torch
from torch import nn
import torch.nn.functional as F
from .solver import anderson

class CMOSMonDEQ(nn.Module):
    """Hopfield/crossbar equilibrium u'=-Γu+Wσ(u)+Ux+b with structural margin."""
    def __init__(self, input_dim, hidden_dim=32, output_dim=1, margin=0.1, gamma0=0.5,
                 s_max=1.0, alpha=0.01, low_rank=None, quantize_w=False, quantize_vref=False,
                 mismatch_sigma=0., output_compliance=False):
        super().__init__(); self.n=hidden_dim; self.margin=float(margin); self.s_max=float(s_max)
        self.alpha=float(alpha); self.quantize_w=quantize_w; self.quantize_vref=quantize_vref
        self.mismatch_sigma=float(mismatch_sigma); self.output_compliance=output_compliance
        self.gamma_raw=nn.Parameter(torch.full((hidden_dim,), math.log(math.expm1(gamma0))))
        self.a=nn.Parameter(torch.randn(low_rank or hidden_dim,hidden_dim)*.03)
        self.s=nn.Parameter(torch.randn(hidden_dim,hidden_dim)*.03)
        self.u=nn.Linear(input_dim,hidden_dim); self.bias=nn.Parameter(torch.zeros(hidden_dim))
        self.readout=nn.Linear(hidden_dim,output_dim)
        self.register_buffer('xbar_levels',torch.linspace(-1,1,17))
    @property
    def gamma(self): return F.softplus(self.gamma_raw)+1e-5
    def matrix(self):
        g=self.gamma
        # s_max W = Γ - mI - AᵀA + S-Sᵀ, hence Γ-sym(s_max W) ⪰ mI.
        A=self.a; gram=A.T@A
        if gram.shape[0]!=self.n: gram=gram[:self.n,:self.n]
        raw=torch.diag(g-self.margin)-gram+self.s-self.s.T
        W=raw/self.s_max
        if self.quantize_w:
            scale=W.abs().amax().clamp_min(1e-8); q=torch.round((W/scale+1)*8).clamp(0,16)
            quant=(self.xbar_levels[q.long()]-0.5)*2*scale
            W=W+(quant-W).detach()
        if self.mismatch_sigma and self.training:
            W=W*torch.exp(torch.randn_like(W)*self.mismatch_sigma)
        return W
    def sigma(self,x): return torch.tanh((1.0-self.alpha)*x)+self.alpha*x
    def field(self,u,x):
        W=self.matrix(); z=self.sigma(u); f=-self.gamma*u+z@W.T+self.u(x)+self.bias
        if self.output_compliance:
            # Destination-voltage-dependent rail factor, deliberately treated as perturbation.
            f=f*torch.sigmoid(4.0*(1.0-u.abs()))
        return f
    def equilibrium(self,x, tol=1e-6,max_iter=200):
        shape=x.shape[:-1]+(self.n,); init=x.new_zeros(shape)
        # normalized damped Euler; conservative step based on an exact operator norm estimate
        def f(v): return self.field(v,x)
        W=self.matrix(); L=float((self.gamma.max()+torch.linalg.matrix_norm(W,2)*(1+self.alpha)+1e-6).detach())
        return anderson(f,init,beta=min(1.,1./L),tol=tol,max_iter=max_iter)
    def forward(self,x,return_info=False):
        if torch.is_grad_enabled() and self.training:
            # Differentiable fixed-point warmup for optimization; inference uses accelerated solve.
            z=x.new_zeros(*x.shape[:-1],self.n); W=self.matrix()
            L=(self.gamma.max()+torch.linalg.matrix_norm(W,2)*(1+self.alpha)).detach().clamp_min(1.)
            beta=1.0/L
            for _ in range(80): z=z+beta*self.field(z,x)
            resid=self.field(z,x).detach().abs().max().item()
            info={'n_iter':80,'final_residual':resid,'converged':resid<1e-5,'cap_hit':resid>=1e-5}
        else: z,info=self.equilibrium(x)
        y=self.readout(z)
        return (y,info) if return_info else y

class PassiveEdgeDEQ(nn.Module):
    """Passive edge ablation: -Γv-Bᵀφ(Bv)+Ux+b."""
    def __init__(self,input_dim,hidden_dim=32,output_dim=1,edges=64,margin=.1):
        super().__init__(); self.n=hidden_dim; self.margin=margin
        self.edge=nn.Parameter(torch.randn(edges,hidden_dim)*.1); self.gamma_raw=nn.Parameter(torch.zeros(hidden_dim))
        self.u=nn.Linear(input_dim,hidden_dim); self.bias=nn.Parameter(torch.zeros(hidden_dim)); self.readout=nn.Linear(hidden_dim,output_dim)
    @property
    def gamma(self): return F.softplus(self.gamma_raw)+self.margin
    def field(self,v,x):
        dif=v@self.edge.T; currents=torch.tanh(dif); return -self.gamma*v-currents@self.edge+self.u(x)+self.bias
    def forward(self,x,return_info=False):
        v,info=anderson(lambda q:self.field(q,x),x.new_zeros(*x.shape[:-1],self.n),beta=.1,tol=1e-6,max_iter=200)
        y=self.readout(v); return (y,info) if return_info else y
