import math
import torch
from torch import nn
import torch.nn.functional as F
from .solver import anderson

class CMOSMonDEQ(nn.Module):
    """Hopfield/crossbar DEQ: F=-Gamma*u+W sigma(u)+Ux+b."""
    def __init__(self,input_dim,hidden_dim=32,output_dim=1,margin=.1,gamma0=.5,s_max=1.,alpha=.01,low_rank=None,quantize_w=False,quantize_vref=False,mismatch_sigma=0.,output_compliance=False,xbar_bits=5,leak_mismatch_sigma=0.,readout='u',skip=False,input_scale=1.):
        super().__init__(); self.n=hidden_dim; self.margin=float(margin); self.s_max=float(s_max); self.alpha=float(alpha); self.rank=low_rank
        self.readout_mode=readout; self.use_skip=bool(skip); self.input_scale=float(input_scale)
        self.quantize_w=quantize_w; self.quantize_vref=quantize_vref; self.xbar_bits=int(xbar_bits); self.mismatch_sigma=float(mismatch_sigma); self.leak_mismatch_sigma=float(leak_mismatch_sigma); self.output_compliance=output_compliance
        self.gamma_raw=nn.Parameter(torch.full((hidden_dim,),math.log(math.expm1(gamma0))))
        r=hidden_dim if low_rank is None else min(int(low_rank),hidden_dim)
        # A implements a bank of r differential transconductance projections; its Gram stamp A^T A is passive.
        # P,Q implement r paired reciprocal crossbar paths whose difference P Q^T-Q P^T is skew-symmetric.
        self.a=nn.Parameter(torch.randn(r,hidden_dim)*.03); self.s=nn.Parameter(torch.randn(r,hidden_dim)*.03); self.q=nn.Parameter(torch.randn(r,hidden_dim)*.03) if low_rank is not None else None
        self.u=nn.Linear(input_dim,hidden_dim); self.bias=nn.Parameter(torch.zeros(hidden_dim)); rd=hidden_dim*(2 if readout=='uz' else 1); self.readout=nn.Linear(rd,output_dim)
        self.skip_layer=nn.Linear(input_dim,output_dim,bias=False) if skip else None
        self.register_buffer('_die',torch.empty(0)); self.register_buffer('_leak_die',torch.empty(0)); self._die_seed=None
    @property
    def gamma(self):
        g=F.softplus(self.gamma_raw)+1e-5
        return g*self._leak_die if self._leak_die.numel() else g
    def clear_die(self): self._die=torch.empty(0,device=self.gamma_raw.device); self._leak_die=torch.empty(0,device=self.gamma_raw.device); self._die_seed=None
    def set_die(self,seed,sigma=None,leak_sigma=None):
        sigma=self.mismatch_sigma if sigma is None else float(sigma); leak_sigma=self.leak_mismatch_sigma if leak_sigma is None else float(leak_sigma)
        gen=torch.Generator(device=self.a.device); gen.manual_seed(int(seed)); self._die=torch.exp(sigma*torch.randn(self.n,self.n,generator=gen,device=self.a.device,dtype=self.a.dtype)); self._leak_die=torch.exp(leak_sigma*torch.randn(self.n,generator=gen,device=self.a.device,dtype=self.a.dtype)); self._die_seed=int(seed)
    def matrix(self,training_draw=False):
        g=F.softplus(self.gamma_raw)+1e-5; skew=self.s.T@self.q-self.q.T@self.s if self.q is not None else self.s-self.s.T; raw=torch.diag(g-self.margin)-self.a.T@self.a+skew; W=raw/self.s_max
        if self.quantize_w:
            # Uniform symmetric 2^bits-level grid; scale is full-scale realized weight.
            levels=2**self.xbar_bits+1; scale=W.detach().abs().amax().clamp_min(1e-12); step=scale/((levels-1)//2)
            q=torch.round((W/step).clamp(-((levels-1)//2),((levels-1)//2)))*step
            W=W+(q-W).detach()
        if self._die.numel(): W=W*self._die
        elif training_draw and self.training and self.mismatch_sigma: W=W*torch.exp(self.mismatch_sigma*torch.randn_like(W))
        return W
    def sigma(self,x): return torch.tanh((1-self.alpha)*x)+self.alpha*x
    def sigma_prime(self,x): return (1-self.alpha)/torch.cosh((1-self.alpha)*x).square()+self.alpha
    def compliance_factors(self,u):
        # Port of fast_heun._leg_factors_fast; u is normalized to +/-1 supply rails.
        lam,scale,xhard,voff,k,c0=.02,1.,1.,.02,2000.,1.
        top=(1-lam*u).clamp_min(0.)*(1-torch.exp(-F.softplus((xhard-u)*scale-voff,beta=k)))/c0
        bot=(1+lam*u).clamp_min(0.)*(1-torch.exp(-F.softplus((xhard+u)*scale-voff,beta=k)))/c0
        return top,bot
    def field(self,u,x,training_draw=False):
        W=self.matrix(training_draw); z=self.sigma(u); injected=z@W.T
        if self.output_compliance:
            top,bot=self.compliance_factors(u)
            currents=z[:,None,:]*W[None,:,:]
            injected=(currents.clamp_min(0.)*top[:,:,None]-(-currents).clamp_min(0.)*bot[:,:,None]).sum(-1)
        return -self.gamma*u+injected+self.u(x*self.input_scale)+self.bias
    def equilibrium(self,x,tol=1e-6,max_iter=200,initial=None):
        init=x.new_zeros(*x.shape[:-1],self.n) if initial is None else initial
        # Damped batched Newton on the exact analytic Jacobian; Anderson remains available
        # as the generic public solver and test path.
        W=self.matrix(); g=self.gamma; v=init.clone(); B=v.reshape(-1,self.n).shape[0]; xx=x.reshape(B,-1)
        for k in range(max_iter):
            f=self.field(v,x).reshape(B,self.n); rel=f.norm(dim=1)/v.reshape(B,self.n).norm(dim=1).clamp_min(1.)
            if bool((rel<=tol).all()): break
            if self.output_compliance:
                # Compliance is state-dependent and breaks the ideal analytic J.
                J=torch.func.vmap(torch.func.jacrev(lambda q,xx: self.field(q[None,:],xx[None,:])[0],argnums=0))(v.reshape(B,self.n),xx)
            else:
                d=self.sigma_prime(v).reshape(B,self.n); J=W[None,:,:]*d[:,None,:]-torch.diag_embed(g.expand(B,-1))
            try: step=torch.linalg.solve(J,-f.unsqueeze(-1)).squeeze(-1).reshape_as(v)
            except RuntimeError: step=f
            old=f.norm(dim=1); scale=torch.ones(B,device=v.device,dtype=v.dtype)
            # Residual-decreasing line search keeps Newton globally safeguarded.
            for _ in range(12):
                cand=v+scale.reshape((-1,)+(1,)*(v.ndim-1))*step
                new=self.field(cand,x).reshape(B,self.n).norm(dim=1)
                bad=new>old
                if not bool(bad.any()): break
                scale=torch.where(bad,scale*.5,scale)
            v=cand
        f=self.field(v,x).reshape(B,self.n); residual=f.norm(dim=1)/v.reshape(B,self.n).norm(dim=1).clamp_min(1.); cap=residual>tol
        its=torch.full((B,),k+1,device=v.device,dtype=torch.long); info={'n_iter':its,'final_residual':residual,'converged':~cap,'cap_hit':cap,'restarts':torch.zeros_like(its),'mean_iter':float(its.float().mean()),'max_iter':int(its.max()),'cap_hits':int(cap.sum()),'max_residual':float(residual.max())}
        return v,info
    def predict_from_state(self,z,x):
        # u/z are node voltages / monotone OTA outputs; skip is a separate feed-forward output transconductor outside feedback.
        feat=z if self.readout_mode=='u' else (self.sigma(z) if self.readout_mode=='z' else torch.cat((z,self.sigma(z)),dim=-1))
        y=self.readout(feat)
        return y+self.skip_layer(x) if self.skip_layer is not None else y
    def forward(self,x,return_info=False,grad='ift-gmres',tol=1e-6,max_iter=200):
        from .implicit import implicit_equilibrium
        with torch.no_grad(): z,info=self.equilibrium(x,tol,max_iter)
        if self.training and grad!='unroll':
            params=tuple(p for p in self.parameters() if p.requires_grad)
            z=implicit_equilibrium(lambda q,xx,*_p:self.field(q,xx),x,z,params,method=grad)
        elif self.training and grad=='unroll':
            z=x.new_zeros(*x.shape[:-1],self.n); L=(self.gamma.max()+torch.linalg.matrix_norm(self.matrix(),2)*(1+self.alpha)).detach().clamp_min(1.); beta=.5/L
            for _ in range(1000):
                r=self.field(z,x); z=z+beta*r
                if float(r.detach().norm(dim=-1).max())<tol: break
        y=self.predict_from_state(z,x); return (y,info) if return_info else y

class PassiveEdgeDEQ(nn.Module):
    def __init__(self,input_dim,hidden_dim=32,output_dim=1,edges=64,margin=.1):
        super().__init__(); self.n=hidden_dim; self.margin=margin; self.edge=nn.Parameter(torch.randn(edges,hidden_dim)*.1); self.gamma_raw=nn.Parameter(torch.zeros(hidden_dim)); self.u=nn.Linear(input_dim,hidden_dim); self.bias=nn.Parameter(torch.zeros(hidden_dim)); self.readout=nn.Linear(hidden_dim,output_dim)
    @property
    def gamma(self): return F.softplus(self.gamma_raw)+self.margin
    def field(self,v,x): return -self.gamma*v-torch.tanh(v@self.edge.T)@self.edge+self.u(x)+self.bias
    def forward(self,x,return_info=False):
        v,info=anderson(lambda q:self.field(q,x),x.new_zeros(*x.shape[:-1],self.n),beta=.1,tol=1e-6,max_iter=200); y=self.readout(v); return (y,info) if return_info else y
