"""Monotone operator splitting for the certified CMOS MonDEQ equilibrium.

In z = sigma(u) coordinates the equilibrium 0 = -Gamma u + W sigma(u) + c is
    0 in A(z) + B(z),  A(z) = Gamma (sigma^{-1}(z) - z),  B(z) = (Gamma - W) z - c.
Because sigma is nondecreasing with slope <= 1, sigma^{-1} - id is monotone, so A
is maximal monotone (separable). The structural certificate Gamma - sym(W) >= mI
makes B m-strongly monotone and L_B = ||Gamma - W||_2 Lipschitz.

* Douglas--Rachford  z <- z + J_B(2 J_A z - z) - J_A z  converges for every eta > 0
  (Lions & Mercier 1979); the equilibrium is J_A(z*).
* Peaceman--Rachford z <- R_B R_A z converges linearly when B is strongly monotone
  and Lipschitz (contraction factor of R_B: sqrt(1 - 4 eta m / (1 + eta L_B)^2) style
  bound; see Giselsson & Boyd 2017); eta ~ 1/sqrt(m L_B) is the usual heuristic.
Winston & Kolter (2020) use the same splitting for ReLU monDEQs with Gamma = I.

Resolvents: J_{eta B} is a linear solve with (I + eta(Gamma - W)) (LU-factored once,
shared across the batch). J_{eta A}(v) is elementwise: find u with
sigma(u) + eta*gamma_i*(u - sigma(u)) = v (strictly increasing in u), solved by
safeguarded Newton/bisection to machine precision; returns (z = sigma(u), u).
Output compliance is NOT covered (it breaks the A+B structure).
"""
import torch


def sigma(u, alpha):
    return torch.tanh((1 - alpha) * u) + alpha * u


def sigma_prime(u, alpha):
    return (1 - alpha) / torch.cosh((1 - alpha) * u).square() + alpha


def _monotone_root(fun, dfun, v, steps=60):
    """Solve fun(u) = v elementwise for strictly increasing fun (safeguarded Newton)."""
    span = torch.maximum(v.abs(), torch.ones_like(v))
    lo, hi = -span * 1e3 - 2, span * 1e3 + 2
    u = v.clone()
    for _ in range(steps):
        f = fun(u) - v
        lo = torch.where(f < 0, u, lo)
        hi = torch.where(f > 0, u, hi)
        cand = u - f / dfun(u).clamp_min(torch.finfo(u.dtype).eps)
        ok = (cand >= lo) & (cand <= hi) & torch.isfinite(cand)
        u = torch.where(f == 0, u, torch.where(ok, cand, 0.5 * (lo + hi)))
    return u


def sigma_inverse(z, alpha, steps=60):
    return _monotone_root(lambda u: sigma(u, alpha), lambda u: sigma_prime(u, alpha), z, steps)


def resolvent_a(v, eta, gamma, alpha, return_u=False):
    q = eta * gamma
    u = _monotone_root(lambda w: sigma(w, alpha) + q * (w - sigma(w, alpha)),
                       lambda w: sigma_prime(w, alpha) * (1 - q) + q, v)
    z = sigma(u, alpha)
    return (z, u) if return_u else z


class SplittingSolver:
    def __init__(self, model, x, eta):
        if getattr(model, 'output_compliance', False):
            raise ValueError('splitting solver does not support output compliance')
        self.model, self.x, self.eta = model, x, float(eta)
        self.W = model.matrix().detach(); self.gamma = model.gamma.detach(); self.alpha = model.alpha
        self.c = (model.u(x * getattr(model, 'input_scale', 1.0)) + model.bias).detach()
        n = model.n
        M = torch.eye(n, device=x.device, dtype=x.dtype) + self.eta * (torch.diag(self.gamma) - self.W)
        self.lu, self.piv = torch.linalg.lu_factor(M)

    def JA(self, v):
        return resolvent_a(v, self.eta, self.gamma, self.alpha, return_u=True)

    def JB(self, v):
        rhs = (v + self.eta * self.c).reshape(-1, self.model.n).T
        return torch.linalg.lu_solve(self.lu, self.piv, rhs).T.reshape_as(v)

    def u_residual(self, u):
        return self.model.field(u, self.x).norm(dim=-1) / u.norm(dim=-1).clamp_min(1.)

    @torch.no_grad()
    def run(self, method='dr', tol=1e-5, max_iter=100, anderson=False, memory=5):
        z = torch.zeros_like(self.c)
        B = len(z)
        its = torch.full((B,), max_iter, dtype=torch.long, device=z.device)
        done = torch.zeros(B, dtype=torch.bool, device=z.device)
        u_out = torch.zeros_like(z)
        hx, hr = [], []
        for k in range(max_iter + 1):
            a, ua = self.JA(z)
            res = self.u_residual(ua)
            newly = (res < tol) & ~done
            its[newly] = k; u_out[newly] = ua[newly]; done |= newly
            if bool(done.all()) or k == max_iter:
                break
            b = self.JB(2 * a - z)
            if method == 'dr':
                nxt = z + b - a
            elif method == 'pr':
                nxt = z + 2 * (b - a)
            else:
                raise ValueError(method)
            if anderson:
                r = nxt - z
                hx.append(nxt); hr.append(r); hx = hx[-memory:]; hr = hr[-memory:]
                if len(hr) > 1:
                    R = torch.stack(hr, 1); G = R @ R.transpose(1, 2)
                    eye = torch.eye(len(hr), device=z.device, dtype=z.dtype)
                    reg = (1e-6 if z.dtype == torch.float32 else 1e-12)
                    G = G + reg * G.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-30)[:, None, None] * eye
                    q = torch.linalg.solve(G, torch.ones(B, len(hr), 1, device=z.device, dtype=z.dtype))
                    q = q / q.sum(1, keepdim=True)
                    nxt = (torch.stack(hx, 1).transpose(1, 2) @ q).squeeze(-1)
            z = torch.where(done[:, None], z, nxt)
        u_out = torch.where(done[:, None], u_out, ua)
        final = self.u_residual(u_out)
        return u_out, {'n_iter': its, 'final_residual': final, 'cap_hit': ~done}


def solve(model, x, eta, method='dr', tol=1e-5, max_iter=100, anderson=False):
    return SplittingSolver(model, x, eta).run(method, tol, max_iter, anderson)
