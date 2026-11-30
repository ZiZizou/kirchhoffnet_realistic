"""Exact implicit differentiation with dense and matrix-free restarted GMRES adjoints."""
import torch
from torch.autograd import Function
LAST_BACKWARD_INFO={}

def gmres(matvec,b,tol=1e-8,max_iter=100):
    beta=b.norm();
    if beta.item()==0: return torch.zeros_like(b),0,0.
    q=[b/beta]; H=b.new_zeros(max_iter+1,max_iter); sol=torch.zeros_like(b); rel=1.
    for j in range(max_iter):
        v=matvec(q[j])
        for i,qi in enumerate(q):
            H[i,j]=torch.dot(qi,v); v=v-H[i,j]*qi
        H[j+1,j]=v.norm()
        if H[j+1,j]>1e-14: q.append(v/H[j+1,j])
        e=b.new_zeros(j+2); e[0]=beta
        y=torch.linalg.lstsq(H[:j+2,:j+1],e).solution
        sol=torch.stack(q[:j+1],dim=1)@y
        rel=float((b-matvec(sol)).norm()/beta)
        if rel<=tol or len(q)<=j+1: return sol,j+1,rel
    return sol,max_iter,rel

class _IFT(Function):
    @staticmethod
    def forward(ctx,x,u,field,method,tol,max_iter,*params):
        ctx.field=field; ctx.method=method; ctx.tol=tol; ctx.max_iter=max_iter; ctx.nparams=len(params); ctx.save_for_backward(x,u,*params); return u
    @staticmethod
    def backward(ctx,grad):
        global LAST_BACKWARD_INFO
        saved=ctx.saved_tensors; x0,u0,*ps=saved; bsz=u0.reshape(-1,u0.shape[-1]).shape[0]; n=u0.shape[-1]
        ys=[]; its=[]; resids=[]
        with torch.enable_grad():
            x=x0.detach().requires_grad_(True); u=u0.detach().requires_grad_(True)
            f=ctx.field(u,x,*ps)
            for k in range(bsz):
                uk=u.reshape(bsz,n)[k]; gk=grad.reshape(bsz,n)[k]
                def fj(q):
                    uu=u.detach().clone().reshape(bsz,n); uu[k]=q
                    return ctx.field(uu.reshape_as(u),x,*ps).reshape(bsz,n)[k]
                if ctx.method=='ift-dense':
                    J=torch.autograd.functional.jacobian(fj,uk,create_graph=False,vectorize=True)
                    y=torch.linalg.solve(J.T,gk); it=n; rr=float((J.T@y-gk).norm()/gk.norm().clamp_min(1e-30))
                else:
                    def jt(q): return torch.autograd.grad(f.reshape(bsz,n)[k],uk,q,retain_graph=True)[0]
                    # Use a leaf state so VJP is exactly the sample Jacobian transpose.
                    uk=uk.detach().requires_grad_(True); out=ctx.field(u.detach().reshape(bsz,n).index_copy(0,torch.tensor([k],device=u.device),uk[None]).reshape_as(u),x,*ps).reshape(bsz,n)[k]
                    def jt(q): return torch.autograd.grad(out,uk,q,retain_graph=True)[0]
                    y,it,rr=gmres(jt,gk,ctx.tol,ctx.max_iter)
                ys.append(y); its.append(it); resids.append(rr)
            y=torch.stack(ys).reshape_as(u)
            grads=torch.autograd.grad(f,(x,*ps),grad_outputs=-y,allow_unused=True)
        LAST_BACKWARD_INFO={'iterations':its,'relative_residual':resids}
        return (grads[0],None,None,None,None,None,*grads[1:])

def implicit_equilibrium(field,x,u_star,params,method='ift-gmres',tol=1e-9,max_iter=100):
    if method not in ('ift-dense','ift-gmres'): raise ValueError('method must be ift-dense or ift-gmres')
    return _IFT.apply(x,u_star,field,method,tol,max_iter,*params)
