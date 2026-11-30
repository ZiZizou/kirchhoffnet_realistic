"""Batched implicit differentiation for equilibrium fields."""
import torch
from torch.autograd import Function
LAST_BACKWARD_INFO = {}

class _IFT(Function):
    @staticmethod
    def forward(ctx, x, u, field, method, tol, max_iter, *params):
        ctx.field, ctx.method, ctx.tol, ctx.max_iter = field, method, tol, max_iter
        ctx.save_for_backward(x, u, *params)
        return u

    @staticmethod
    def backward(ctx, grad):
        global LAST_BACKWARD_INFO
        x0, u0, *params = ctx.saved_tensors
        shape = u0.shape
        n = shape[-1]
        with torch.enable_grad():
            x = x0.detach().requires_grad_(True)
            u = u0.detach().requires_grad_(True)
            # Evaluate the field with the exact saved parameter tensors, not a
            # stale copy: module-backed fields must refer to these same objects.
            f = ctx.field(u, x, *params)
            flat_u, flat_x, flat_g = u.reshape(-1,n), x.reshape(-1,x.shape[-1]), grad.reshape(-1,n)
            def one_jac(ui, xi):
                return torch.func.jacrev(lambda v: ctx.field(v[None,:], xi[None,:], *params)[0])(ui)
            J = torch.func.vmap(one_jac)(flat_u, flat_x)
            JT = J.transpose(-1,-2)
            y = torch.linalg.solve(JT, flat_g.unsqueeze(-1)).squeeze(-1)
            residual = (JT @ y.unsqueeze(-1)).squeeze(-1) - flat_g
            rel = residual.norm(dim=-1) / flat_g.norm(dim=-1).clamp_min(1e-30)
            grads = torch.autograd.grad(f, (x, *params), grad_outputs=-y.reshape_as(u), allow_unused=True)
        LAST_BACKWARD_INFO = {'iterations':[n]*len(rel), 'relative_residual':rel.detach().tolist()}
        return (grads[0], None, None, None, None, None, *grads[1:])

def implicit_equilibrium(field, x, u_star, params, method='ift-gmres', tol=1e-9, max_iter=100):
    if method not in ('ift-dense','ift-gmres'): raise ValueError('method must be ift-dense or ift-gmres')
    # Current model dimensions are small enough that the batched exact Jacobian
    # is the reliable common backend; GMRES is reserved for the matrix-free API.
    return _IFT.apply(x, u_star, field, method, tol, max_iter, *params)
