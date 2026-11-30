"""Mismatch component ablation (lead rewrite: faster, unbuffered, correct Jacobian).

Applies 10% multiplicative lognormal mismatch to one component at a time and
reports raw val RMSE (first 1000 val samples, 10 dies).
"""
import sys, json, torch
sys.path.insert(0, '.')
from cmos_mondeq.eval_convergence import _load
from bench.datasets import rmse_raw

torch.set_num_threads(1)
SIG = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10; DIES = 10; NS = 1000


def run(m, x, y, stats):
    u, info = m.equilibrium(x, 1e-7, 400)
    return float(rmse_raw(m.predict_from_state(u, x), y, stats)), int(info['cap_hits'])


@torch.no_grad()
def ev(path):
    ck, m, x, y, stats = _load(path, 'val')
    x, y = x[:NS], y[:NS]
    m.eval(); m.clear_die()
    nominal, _ = run(m, x, y, stats)
    n = m.n; eye = torch.eye(n, dtype=x.dtype)
    W = m.matrix().clone(); g = m.gamma.clone()
    U0 = m.u.weight.clone(); R0 = m.readout.weight.clone()
    out = {'nominal_raw': nominal}
    modes = ['all_W', 'diag_W', 'offdiag_W', 'leak', 'U', 'readout', 'all_W+leak+U+readout']
    for mode in modes:
        vals = []; caps = 0
        for seed in range(DIES):
            gen = torch.Generator().manual_seed(1000 + seed)
            d = torch.exp(SIG * torch.randn(n, n, generator=gen, dtype=x.dtype))
            dl = torch.exp(SIG * torch.randn(n, generator=gen, dtype=x.dtype))
            du = torch.exp(SIG * torch.randn(U0.shape, generator=gen, dtype=x.dtype))
            dr = torch.exp(SIG * torch.randn(R0.shape, generator=gen, dtype=x.dtype))
            die = torch.ones(n, n, dtype=x.dtype); leak = torch.ones(n, dtype=x.dtype)
            if mode in ('all_W', 'all_W+leak+U+readout'): die = d
            if mode == 'diag_W': die = eye * d + (1 - eye)
            if mode == 'offdiag_W': die = (1 - eye) * d + eye
            if mode in ('leak', 'all_W+leak+U+readout'): leak = dl
            m._die = die; m._leak_die = leak
            if mode in ('U', 'all_W+leak+U+readout'): m.u.weight.copy_(U0 * du)
            if mode in ('readout', 'all_W+leak+U+readout'): m.readout.weight.copy_(R0 * dr)
            r, c = run(m, x, y, stats); vals.append(r); caps += c
            m.u.weight.copy_(U0); m.readout.weight.copy_(R0); m.clear_die()
        t = torch.tensor(vals)
        out[mode] = {'mean': float(t.mean()), 'worst': float(t.max()), 'newton_caps': caps}
        print(path, mode, out[mode], flush=True)
    # structure / amplification at nominal equilibria
    u, _ = m.equilibrium(x[:200], 1e-8, 400)
    sp = m.sigma_prime(u)
    J = W[None] * sp[:, None, :] - torch.diag(g)[None]        # J = -Gamma + W diag(sigma')
    Jinv = torch.linalg.inv(J)
    out['W_diag_mean'] = float(W.diag().mean()); out['W_offdiag_absmean'] = float((W - torch.diag(W.diag())).abs().sum() / (n * n - n))
    out['gamma_mean'] = float(g.mean())
    out['net_self_damping_mean(gamma - W_ii*sigma_prime)'] = float((g - W.diag() * sp).mean())
    out['Jinv_2norm_median'] = float(torch.linalg.matrix_norm(Jinv, 2).median())
    out['Jinv_2norm_max'] = float(torch.linalg.matrix_norm(Jinv, 2).max())
    out['W_2norm'] = float(torch.linalg.matrix_norm(W, 2))
    out['U_absmax'] = float(U0.abs().max()); out['readout_absmax'] = float(R0.abs().max())
    return out


res = {}
for margin in ():
    p = f'runs/f2_sweep/lr1e-2_m{margin}_u_skipon.pt'
    res[margin] = ev(p)
    print(json.dumps({margin: res[margin]}), flush=True)
json.dump(res, open('runs/mm_diag/diagnose.json', 'w'), indent=2)

import sys as _s
r = ev(_s.argv[1]); print(json.dumps(r), flush=True)
json.dump(r, open(_s.argv[1].replace(".pt", "_diag.json"), "w"), indent=2)
