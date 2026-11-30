"""Batched implicit differentiation for equilibrium fields."""
import torch
from torch.autograd import Function

LAST_BACKWARD_INFO = {}


def _batched_gmres(matvec, b, tol, max_iter):
    """Independent, unrestarted GMRES for each batch member, vectorized over batch."""
    batch, n = b.shape
    beta = b.norm(dim=-1)
    denom = beta.clamp_min(torch.finfo(b.dtype).tiny)
    q0 = b / denom[:, None]
    Q = [q0]
    H = b.new_zeros(batch, max_iter + 1, max_iter)
    rhs = b.new_zeros(batch, max_iter + 1)
    rhs[:, 0] = beta
    y = b.new_zeros(batch, 0)
    rel = torch.ones_like(beta)
    active = beta > 0
    its = torch.zeros(batch, dtype=torch.long, device=b.device)
    for k in range(max_iter):
        v = matvec(Q[k])
        # Batched modified Gram-Schmidt, coefficients are per sample.
        for j in range(k + 1):
            h = (Q[j] * v).sum(-1)
            H[:, j, k] = h
            v = v - h[:, None] * Q[j]
        hnext = v.norm(dim=-1)
        H[:, k + 1, k] = hnext
        Q.append(v / hnext.clamp_min(torch.finfo(b.dtype).tiny)[:, None])
        hk = H[:, :k + 2, :k + 1]
        gk = rhs[:, :k + 2]
        # Least-squares solution for each independent system.
        y = torch.linalg.lstsq(hk, gk.unsqueeze(-1)).solution.squeeze(-1)
        residual = gk - (hk @ y.unsqueeze(-1)).squeeze(-1)
        rel = residual.norm(dim=-1) / denom
        its = torch.where(active, torch.full_like(its, k + 1), its)
        active = active & (rel > tol) & (hnext > torch.finfo(b.dtype).eps)
        if not bool(active.any()):
            break
    qmat = torch.stack(Q[:k + 1], dim=1)
    solution = (qmat * y[:, :k + 1, None]).sum(dim=1)
    return solution, its, rel


class _IFT(Function):
    @staticmethod
    def forward(ctx, x, u, field, method, tol, max_iter, *params):
        ctx.field, ctx.method, ctx.tol, ctx.max_iter = field, method, tol, max_iter
        ctx.save_for_backward(x, u, *params)
        return u

    @staticmethod
    def backward(ctx, grad):
        global LAST_BACKWARD_INFO
        x0, u0, *_saved_params = ctx.saved_tensors
        n = u0.shape[-1]
        with torch.enable_grad():
            x = x0.detach().requires_grad_(True)
            u = u0.detach().requires_grad_(True)
            # Closure resolves module parameters live; saved tensor identity is irrelevant.
            f = ctx.field(u, x, *_saved_params)
            flat_u = u.reshape(-1, n)
            flat_x = x.reshape(-1, x.shape[-1])
            flat_g = grad.reshape(-1, n)
            if ctx.method == 'ift-dense':
                def one_jac(ui, xi):
                    return torch.func.jacrev(lambda v: ctx.field(v[None, :], xi[None, :])[0])(ui)
                J = torch.func.vmap(one_jac)(flat_u, flat_x)
                y = torch.linalg.solve(J.transpose(-1, -2), flat_g.unsqueeze(-1)).squeeze(-1)
                iterations = torch.full((len(flat_g),), n, device=grad.device, dtype=torch.long)
            else:
                def jt_matvec(v):
                    # A single VJP evaluates J^T v for all independent samples.
                    (out,) = torch.autograd.grad(f, u, grad_outputs=v.reshape_as(u), retain_graph=True)
                    return out.reshape(-1, n)
                y, iterations, _ = _batched_gmres(jt_matvec, flat_g, ctx.tol, ctx.max_iter)
            # The field closes over live module Parameters. Differentiate w.r.t.
            # those live tensors, not the copies passed through apply.
            live = tuple(_saved_params)
            rel = (jt_matvec(y) - flat_g).norm(dim=-1) / flat_g.norm(dim=-1).clamp_min(1e-30) if ctx.method == 'ift-gmres' else (torch.bmm(J.transpose(-1,-2), y.unsqueeze(-1)).squeeze(-1)-flat_g).norm(dim=-1) / flat_g.norm(dim=-1).clamp_min(1e-30)
            gradients = torch.autograd.grad(f, (x, *live), grad_outputs=-y.reshape_as(u), allow_unused=True)
            grad_x, *grad_params = gradients
        LAST_BACKWARD_INFO = {'iterations': iterations.detach().tolist(), 'relative_residual': rel.detach().tolist()}
        # Returned parameter gradients must correspond exactly to explicit inputs.
        return (grad_x, None, None, None, None, None, *grad_params)


def _parameters_from_field(field):
    # Bound closures can expose a module via a default/closure; model.forward
    # supplies a lambda whose closure contains self. Locate its live parameters.
    closure = getattr(field, '__closure__', None) or ()
    for cell in closure:
        try:
            obj = cell.cell_contents
        except ValueError:
            continue
        if hasattr(obj, 'parameters'):
            return tuple(p for p in obj.parameters() if p.requires_grad)
    return ()


def implicit_equilibrium(field, x, u_star, params, method='ift-gmres', tol=1e-9, max_iter=100):
    if method not in ('ift-dense', 'ift-gmres'):
        raise ValueError('method must be ift-dense or ift-gmres')
    # Keep parameter inputs as autograd edges; closure evaluation is live.
    return _IFT.apply(x, u_star, field, method, tol, max_iter, *params)
