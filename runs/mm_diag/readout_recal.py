"""Per-die readout re-calibration experiment (lead, 2026-11-30).

For each frozen die (mismatch on W, leak, U and readout at sigma), refit ONLY the
linear readout (+ skip path) by least squares on a small calibration set measured
on that die, then evaluate on the test split. Models a cheap per-chip trim of the
output layer (digital or programmable), since mismatch is static per chip.
Usage: python readout_recal.py CKPT SIGMA [NCAL]
"""
import sys, json, torch
sys.path.insert(0, '.')
from cmos_mondeq.eval_convergence import _load
from bench.datasets import rmse_raw

torch.set_num_threads(4)
ck_path, SIG = sys.argv[1], float(sys.argv[2]); NCAL = int(sys.argv[3]) if len(sys.argv) > 3 else 256
DIES = 10


@torch.no_grad()
def main():
    ck, m, xv, yv, stats = _load(ck_path, 'val')
    _, _, xt, yt, _ = _load(ck_path, 'test')
    xc, yc = xv[:NCAL], yv[:NCAL]           # calibration samples (from val split)
    n = m.n; U0 = m.u.weight.clone(); R0 = m.readout.weight.clone(); Rb0 = m.readout.bias.clone()
    has_skip = getattr(m, 'skip_layer', None) is not None
    S0 = m.skip_layer.weight.clone() if has_skip else None
    m.clear_die()
    u, _ = m.equilibrium(xt, 1e-7, 400); nominal = float(rmse_raw(m.predict_from_state(u, xt), yt, stats))
    rows = []
    for seed in range(DIES):
        g = torch.Generator().manual_seed(7000 + seed)
        d = torch.exp(SIG * torch.randn(n, n, generator=g, dtype=xt.dtype))
        dl = torch.exp(SIG * torch.randn(n, generator=g, dtype=xt.dtype))
        du = torch.exp(SIG * torch.randn(U0.shape, generator=g, dtype=xt.dtype))
        dr = torch.exp(SIG * torch.randn(R0.shape, generator=g, dtype=xt.dtype))
        m._die = d; m._leak_die = dl; m.u.weight.copy_(U0 * du); m.readout.weight.copy_(R0 * dr)
        ut, _ = m.equilibrium(xt, 1e-7, 400)
        before = float(rmse_raw(m.predict_from_state(ut, xt), yt, stats))
        # refit readout (+skip) on calibration set measured on this die
        uc, _ = m.equilibrium(xc, 1e-7, 400)
        feats_c = [uc] + ([xc] if has_skip else []) + [torch.ones(len(xc), 1, dtype=xc.dtype)]
        feats_t = [ut] + ([xt] if has_skip else []) + [torch.ones(len(xt), 1, dtype=xt.dtype)]
        Fc = torch.cat(feats_c, 1).double(); Ft = torch.cat(feats_t, 1).double()
        lam = 1e-6 * torch.eye(Fc.shape[1], dtype=torch.float64)
        w = torch.linalg.solve(Fc.T @ Fc + lam, Fc.T @ yc.double())
        pt = (Ft @ w).to(yt.dtype)
        after = float(rmse_raw(pt, yt, stats))
        rows.append((before, after))
        print(f'die {seed}: before {before:.3f}  after readout recal {after:.3f}', flush=True)
        m.u.weight.copy_(U0); m.readout.weight.copy_(R0); m.clear_die()
    b = torch.tensor([r[0] for r in rows]); a = torch.tensor([r[1] for r in rows])
    out = {'checkpoint': ck_path, 'sigma': SIG, 'ncal': NCAL, 'nominal_test_raw': nominal,
           'before_mean': float(b.mean()), 'before_worst': float(b.max()),
           'after_mean': float(a.mean()), 'after_worst': float(a.max())}
    print(json.dumps(out))
    json.dump(out, open(ck_path.replace('.pt', f'_recal_s{SIG}.json'), 'w'), indent=2)


main()
