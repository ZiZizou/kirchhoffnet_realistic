"""Implicit differentiation using exact IFT and matrix-free GMRES."""
import torch
from torch.autograd import Function

def gmres(matvec,b,tol=1e-8,max_iter=100):
    shape=b.shape; rhs=b.reshape(-1); beta=rhs.norm();
    if beta==0: return torch.zeros_like(b)
    Q=[rhs/beta]; H=rhs.new_zeros((max_iter+1,max_iter)); best=Q[0]*beta
    for j in range(max_iter):
        v=matvec(Q[j]);
        for i,q in enumerate(Q): H[i,j]=torch.dot(q,v); v=v-H[i,j]*q
        H[j+1,j]=v.norm()
        if H[j+1,j]>1e-14: Q.append(v/H[j+1,j])
        e=rhs.new_zeros(j+2); e[0]=beta
        y=torch.linalg.lstsq(H[:j+2,:j+1],e).solution
        best=torch.stack(Q[:j+1],1)@y
        if (rhs-matvec(best)).norm() <= tol*max(1.,beta.item()): break
        if len(Q)<=j+1: break
    return best.reshape(shape)

class ImplicitEquilibrium(Function):
    @staticmethod
    def forward(ctx, x, *args):
        # args: equilibrium tensor, callable field and parameters are not tensor-custom args here
        raise RuntimeError('Use implicit_equilibrium(model, x, equilibrium) wrapper')

def implicit_equilibrium(field, x, u_star, params, dense_threshold=64, tol=1e-9):
    """Autograd wrapper with gradients for x and all explicit parameters."""
    class _IFT(Function):
        @staticmethod
        def forward(ctx,x,u,*ps): ctx.field=field; ctx.save_for_backward(x,u,*ps); return u
        @staticmethod
        def backward(ctx,grad):
            saved=ctx.saved_tensors; x0,u0,*ps0=saved
            with torch.enable_grad():
                x=x0.detach().requires_grad_(True); u=u0.detach().requires_grad_(True)
                ps=[p.detach().requires_grad_(True) for p in ps0]
                f=field(u,x,*ps)
                n=u.numel()
                if n<=dense_threshold:
                    J=torch.autograd.functional.jacobian(lambda q:field(q,x,*ps),u,vectorize=True).reshape(n,n)
                    y=torch.linalg.solve(J.T,grad.reshape(-1)).reshape_as(u)
                else:
                    def jt(v): return torch.autograd.grad(f,u,v,retain_graph=True)[0]
                    y=gmres(jt,grad,tol=tol)
                grads=torch.autograd.grad(f,(x,*ps),grad_outputs=-y,allow_unused=True)
            return (grads[0],None,*grads[1:])
    return _IFT.apply(x,u_star,*params)
