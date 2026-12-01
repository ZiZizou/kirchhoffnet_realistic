#!/usr/bin/env python
"""Post-hoc aggregation of the yield-vs-accuracy Pareto sweep (Claim 1, Step 1B).

Reads every ``runs/pareto/<name>.json`` produced by ``runs/pareto/launch.py``,
recomputes the yield certificates *post hoc* from the saved checkpoints (for
every bound kind requested on the command line) and writes

  * ``runs/pareto/summary.json``      - the machine-readable aggregate
  * ``runs/pareto/pareto_<ds>.png``   - nominal test RMSE vs empirical yield
  * ``runs/pareto/pareto_refit_<ds>.png`` - die-mean RMSE (after readout refit)

Conventions used throughout (see ``cmos_mondeq/yield_bound.py``):

* ``phi(model, sigma, delta, kind)``            -> Phi, the certified perturbation threshold
* ``yield_margin(model, sigma, delta, kind)``    -> lambda_min(M_bar) - Phi, the certificate
                                                     slack; the model is CERTIFIED iff this
                                                     is > 0 (Theorem 1 in
                                                     ``docs/icml_mondeq/theory_thm1.md``).
* the empirical yield is the fraction of the 1000 dies with lambda_min(M_die) > 0.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RUN_DIR = os.path.join(ROOT, 'runs', 'pareto')
CKPT_DIR = os.path.join(RUN_DIR, 'ckpt')

SIGMAS = [0.07, 0.116, 0.15, 0.20]
DELTAS = [0.05, 0.01, 0.001]
KINDS = ['split2', 'split', 'gaussian_taylor', 'worstcase_spectral', 'gauss_proxy']
CERT_KIND = 'split2'          # the rigorous + tighter certificate family
PROXY_KIND = 'gauss_proxy'    # NON-rigorous calibrated predictor (never a certificate)
ARMS = ['U', 'Y', 'Y2a', 'Y2b', 'Y2c', 'Y2d']
R2_ARMS = ['Y2a', 'Y2b', 'Y2c', 'Y2d']
PHASE_DELTA = 0.01            # delta used for the phase-transition prediction
CANONICAL_DELTA = 0.01        # delta used to flag certified points for arm U
MGRID = [0.0, 0.25, 0.5, 0.75, 1.25]   # hypothetical margins for the root search
JIT = 0.012                            # horizontal jitter for the arm-Y markers
R2_STYLE = (('Y2a', 'tab:red', '^'), ('Y2b', 'tab:orange', 'D'), ('Y2c', 'tab:purple', 'v'),
            ('Y2d', 'tab:brown', 'P'))
_ARM_RE = re.compile(r'(?:^|_)(U|Y2a|Y2b|Y2c|Y2d|Y)(?:_|$)')
_INIT_RE = re.compile(r'_m([0-9p]+)_s\d+\.pt$')


def _arm_of(name):
    """Arm label of a run name.

    Round-1 runs are ``<arm>_<dataset>_...``; round-2 runs are prefixed with
    ``R2_`` (``R2_Y2a_<dataset>_...``).
    """
    m = _ARM_RE.search(name)
    return m.group(1) if m else name.split('_')[0]


def _init_tag_of(args):
    """Short tag of the checkpoint a run was initialised from (round 2)."""
    init = args.get('init_checkpoint')
    if not init:
        return 'scratch'
    m = _INIT_RE.search(os.path.basename(init))
    return ('m' + m.group(1)) if m else 'init'

# MLP references (bench/README.md, n=32 rows; test RMSE raw, mean of seeds 0-2)
MLP_REFERENCE = {
    'friedman2': [
        {'label': 'MLP 6763p (4x[45,45,45,51])', 'raw': 5.10900, 'norm': 0.01351},
        {'label': 'MLP 1069p (9,93)', 'raw': 8.95996, 'norm': 0.02369},
    ],
    'lms_eq': [
        {'label': 'MLP n=32 1x[224]', 'raw': 0.06875, 'norm': None},
        {'label': 'MLP n=32 2x[44,44]', 'raw': 0.05076, 'norm': None},
    ],
    'lasso': [
        {'label': 'MLP n=32 1x[75]', 'raw': 0.1181, 'norm': None},
        {'label': 'MLP n=32 2x[41,41]', 'raw': 0.0954, 'norm': None},
    ],
}


# --------------------------------------------------------------------- helpers
def _ms(vals):
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return {'mean': None, 'std': None, 'n': 0, 'per_seed': []}
    return {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=0)),
            'n': len(vals), 'per_seed': vals}


def _pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a, b):
    try:
        from scipy.stats import spearmanr
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
            return None
        return float(spearmanr(a, b).statistic)
    except Exception:
        return None


def _fmt_cfg(r):
    if r['arm'] == 'U':
        return 'm%g' % r['margin']
    if r['arm'].startswith('Y2'):
        # round-2 arms: the starting point (arm-U checkpoint) is part of the
        # configuration, so it has to be part of the label
        return '%s_d%g_l%g' % (r.get('init_tag') or 'scratch', r['yield_delta'],
                               r['yield_lambda'])
    return 'd%g_l%g' % (r['yield_delta'], r['yield_lambda'])


# ------------------------------------------------------------------ checkpoint
def _load_model(path):
    import inspect
    import torch
    from cmos_mondeq.model import CMOSMonDEQ
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck.get('model_config') or {})
    allowed = set(inspect.signature(CMOSMonDEQ.__init__).parameters)
    cfg = {k: v for k, v in cfg.items() if k in allowed}
    model = CMOSMonDEQ(**cfg)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck


def _diag_gauss_root(model, sigma, delta, margin_grid=None):
    """Diagonal-only Gaussian prediction of the required margin.

    ``m* ~ z * sigma * max_i sqrt(gamma_i^2 + (s_max W_ii)^2)`` (the linearised
    diagonal deviation of Theorem 1, with the union-bound quantile
    ``z = Phi^{-1}(1 - delta/n)`` used by the repo's own differentiable
    surrogate in ``yield_bound._split_components``).  ``W_ii`` depends on the
    margin (W_ii = (gamma - m - (a^T a)_ii) / s_max), so the equation is solved
    by a damped fixed-point iteration.
    """
    import torch
    from cmos_mondeq import yield_bound as yb
    w, g = yb._nominal(model)
    n = model.n
    smax = float(model.s_max)
    ataa = (model.a.detach().double().T @ model.a.detach().double())
    gam = g.detach().cpu().numpy()
    z = float(__import__('scipy.special', fromlist=['ndtri']).ndtri(1.0 - delta / n))
    m = 0.0
    for _ in range(60):
        sw = gam - m - ataa.diagonal().cpu().numpy()      # s_max * W_ii(m)
        r = float(np.sqrt(np.max(gam ** 2 + sw ** 2)))
        m_new = z * float(sigma) * r
        m = 0.5 * m + 0.5 * m_new
    return {'m_star': float(m), 'z': z, 'sigma': float(sigma), 'delta': float(delta)}


def cert_worker(name):
    """Post-hoc certificates + allocation + phase analysis for one checkpoint."""
    import torch
    torch.set_num_threads(1)
    out = {'name': name, 'cert_slack': {}, 'phi': {}, 'allocation': {}, 'phase': {},
           'errors': []}
    path = os.path.join(CKPT_DIR, name + '.pt')
    try:
        model, ck = _load_model(path)
    except Exception as exc:
        out['errors'].append('load: %s' % exc)
        return out
    from cmos_mondeq import yield_bound as yb
    with torch.no_grad():
        for kind in KINDS:
            out['cert_slack'][kind] = {}
            out['phi'][kind] = {}
            for sigma in SIGMAS:
                for delta in DELTAS:
                    key = '%g|%g' % (sigma, delta)
                    try:
                        out['cert_slack'][kind][key] = float(
                            yb.yield_margin(model, sigma, delta, leak_sigma=sigma, kind=kind))
                    except Exception as exc:
                        out['cert_slack'][kind][key] = None
                        out['errors'].append('%s s=%g d=%g: %s' % (kind, sigma, delta, exc))
                    try:
                        out['phi'][kind][key] = float(
                            yb.phi(model, sigma, delta, leak_sigma=sigma, kind=kind))
                    except Exception as exc:
                        out['phi'][kind][key] = None

        # ---------------- gauss_proxy calibration (non-rigorous predictor)
        # Monte-Carlo the eigenvalue deficit  lambda_min(M_nominal) - lambda_min(M_die)
        # and compare its 1-delta quantile with the proxy's Phi.
        for sigma in (0.116,):
            delta = 0.01
            try:
                phi_gp = float(yb.phi(model, sigma, delta, leak_sigma=sigma,
                                      kind='gauss_proxy'))
                nom = yb.nominal_operator(model)
                lam_nom = float(torch.linalg.eigvalsh((nom + nom.T) / 2).min())
                vals = []
                for s in range(1000):
                    model.set_die(700000 + s, sigma, leak_sigma=sigma, components='W,leak')
                    R = yb.realized_operator(model)
                    vals.append(float(torch.linalg.eigvalsh((R + R.T) / 2).min()))
                model.clear_die()
                arr = np.asarray(vals)
                out['proxy_calib'] = {
                    'sigma': sigma, 'delta': delta, 'phi_gauss_proxy': phi_gp,
                    'q_deficit': float(np.quantile(lam_nom - arr, 1.0 - delta)),
                    'lam_nom': lam_nom, 'empirical_yield': float((arr > 0).mean()),
                    'max_deficit': float((lam_nom - arr).max()),
                }
            except Exception as exc:
                out['errors'].append('proxy_calib: %s' % exc)

        # ---------------- allocation / operator statistics
        mv = model.margin_vector.detach().double()
        g = (torch.nn.functional.softplus(model.gamma_raw) + 1e-5).detach().double()
        W = model.matrix().detach().double()
        smax = float(model.s_max)
        diag_w = torch.diagonal(W).cpu().numpy()
        diag_g = g.cpu().numpy()
        nom = yb.nominal_operator(model)
        lam_nom = float(torch.linalg.eigvalsh((nom + nom.T) / 2).min())
        ataa = (model.a.detach().double().T @ model.a.detach().double())
        ataa_ii = torch.diagonal(ataa).cpu().numpy()
        mv_np = mv.cpu().numpy()
        alloc = {
            'learn_margin': bool(getattr(model, 'learn_margin', False)),
            'margin_min': float(mv.min()), 'margin_mean': float(mv.mean()),
            'margin_max': float(mv.max()), 'margin_std': float(mv.std(unbiased=False)),
            'margin_cv': float(mv.std(unbiased=False) / mv.mean()) if float(mv.mean()) > 0 else None,
            'margin_min_floor': float(getattr(model, 'margin_min', 0.0)),
            'gamma_min': float(g.min()), 'gamma_mean': float(g.mean()),
            'gamma_max': float(g.max()), 'gamma_std': float(g.std(unbiased=False)),
            'wii_abs_mean': float(np.abs(diag_w).mean()),
            'wii_abs_max': float(np.abs(diag_w).max()),
            'wii_abs_min': float(np.abs(diag_w).min()),
            'swii_abs_mean': float(smax * np.abs(diag_w).mean()),
            'swii_abs_max': float(smax * np.abs(diag_w).max()),
            'lam_min_nominal': lam_nom,
            'lam_min_ataa': float(torch.linalg.eigvalsh(ataa).min()),
            's_max': smax,
            'per_unit': {'m': mv_np.tolist(), 'gamma': diag_g.tolist(),
                         'wii': diag_w.tolist(), 'ataa_ii': ataa_ii.tolist()},
        }
        # selectivity: is the learned margin correlated with the mismatch drivers?
        ratio = np.abs(diag_g / np.where(np.abs(diag_w) < 1e-12, np.nan, diag_w))
        with np.errstate(invalid='ignore'):
            ratio_c = np.nan_to_num(ratio, nan=0.0, posinf=0.0)
        alloc['corr'] = {
            'm_vs_gamma': _pearson(mv_np, diag_g),
            'm_vs_abswii': _pearson(mv_np, np.abs(diag_w)),
            'm_vs_gamma_over_abswii': _pearson(mv_np, ratio_c),
            'm_vs_ataa_ii': _pearson(mv_np, ataa_ii),
            'abswii_vs_gamma': _pearson(np.abs(diag_w), diag_g),
            'spearman_m_vs_gamma': _spearman(mv_np, diag_g),
            'spearman_m_vs_abswii': _spearman(mv_np, np.abs(diag_w)),
            'spearman_m_vs_gamma_over_abswii': _spearman(mv_np, ratio_c),
        }
        # per-unit diagonal-only Gaussian requirement (arm Y: per-unit margin)
        try:
            dg = _diag_gauss_root(model, 0.116, PHASE_DELTA)
            alloc['diag_gauss_m_star_0.116'] = dg['m_star']
            alloc['diag_gauss_z'] = dg['z']
        except Exception as exc:
            out['errors'].append('diag_gauss: %s' % exc)
        out['allocation'] = alloc

        # ---------------- phase analysis (uniform-margin arm only)
        if not getattr(model, 'learn_margin', False):
            orig = float(model.margin)
            for sigma in SIGMAS:
                rec = {}
                # split2 certificate root over a hypothetical margin
                curve = []
                for mg in MGRID:
                    model.margin = float(mg)
                    try:
                        s = float(yb.yield_margin(model, sigma, PHASE_DELTA,
                                                  leak_sigma=sigma, kind=CERT_KIND))
                    except Exception as exc:
                        s = None
                        out['errors'].append('phase s=%g m=%g: %s' % (sigma, mg, exc))
                    curve.append([mg, s])
                rec['split2_curve'] = curve
                xs = [c[0] for c in curve if c[1] is not None]
                ys = [c[1] for c in curve if c[1] is not None]
                root = None
                if len(xs) >= 2:
                    if ys[0] > 0:
                        root = 0.0
                    elif ys[-1] > 0:
                        for i in range(len(xs) - 1):
                            if ys[i] <= 0 < ys[i + 1]:
                                t = (0 - ys[i]) / (ys[i + 1] - ys[i])
                                root = xs[i] + t * (xs[i + 1] - xs[i])
                                break
                rec['split2_m_star'] = root
                rec['split2_m_star_max_grid'] = MGRID[-1]
                try:
                    rec['diag_gauss_m_star'] = _diag_gauss_root(model, sigma, PHASE_DELTA)['m_star']
                except Exception:
                    rec['diag_gauss_m_star'] = None
                model.margin = orig
                out['phase']['%g' % sigma] = rec
    return out


# ------------------------------------------------------------------ run json IO
def collect_runs():
    runs = []
    if not os.path.isdir(RUN_DIR):
        return runs
    for fn in sorted(os.listdir(RUN_DIR)):
        if not fn.endswith('.json') or fn in ('summary.json', 'jobs.json'):
            continue
        name = fn[:-5]
        try:
            with open(os.path.join(RUN_DIR, fn)) as f:
                s = json.load(f)
        except Exception:
            continue
        if 'args' not in s:
            continue
        a = s['args']
        rec = {
            'name': name, 'dataset': a['dataset'], 'seed': a['seed'],
            'arm': _arm_of(name),
            'margin': a.get('margin'), 'learn_margin': bool(a.get('learn_margin', False)),
            'margin_min': a.get('margin_min', 0.0), 'margin_l1': a.get('margin_l1', 0.0),
            'yield_lambda': a.get('yield_lambda', 0.0), 'yield_delta': a.get('yield_delta'),
            'yield_kind': a.get('yield_kind'), 'lr': a.get('lr'), 'epochs': a.get('epochs'),
            'init_checkpoint': a.get('init_checkpoint'),
            'init_tag': _init_tag_of(a),
            'yield_warmup': a.get('yield_warmup', 0),
            'test_rmse_normalized': s.get('test_rmse_normalized'),
            'test_rmse_raw': s.get('test_rmse_raw'),
            'best_val_rmse_normalized': s.get('best_val_rmse_normalized'),
            'wall_time_sec': s.get('wall_time_sec'),
            'margin_allocation_train': s.get('margin_allocation'),
            'per_sigma': {},
        }
        de = s.get('die_evaluation') or {}
        for sg in SIGMAS:
            e = de.get('%g' % sg)
            if e is None:
                continue
            rec['per_sigma']['%g' % sg] = {
                'empirical_yield': e.get('empirical_yield'),
                'n_stable': e.get('n_stable'), 'n_dies': e.get('n_dies'),
                'lambda_min_median': e.get('lambda_min_median'),
                'lambda_min_q05': e.get('lambda_min_q05'),
                'lambda_min_mean': e.get('lambda_min_mean'),
                'rmse_all_mean': (e.get('rmse_normalized_all') or {}).get('mean'),
                'rmse_all_median': (e.get('rmse_normalized_all') or {}).get('median'),
                'rmse_stable_mean': (e.get('rmse_normalized_stable') or {}).get('mean'),
                'rmse_raw_all_mean': (e.get('rmse_raw_all') or {}).get('mean'),
                'rmse_raw_stable_mean': (e.get('rmse_raw_stable') or {}).get('mean'),
                'refit_rmse_all_mean': (e.get('refit_rmse_normalized_all') or {}).get('mean'),
                'refit_rmse_stable_mean': (e.get('refit_rmse_normalized_stable') or {}).get('mean'),
                'refit_rmse_raw_all_mean': (e.get('refit_rmse_raw_all') or {}).get('mean'),
                'refit_rmse_raw_stable_mean': (e.get('refit_rmse_raw_stable') or {}).get('mean'),
                'cap_hit_samples': e.get('cap_hit_samples'),
                'nonconverged_samples': e.get('nonconverged_samples'),
                'in_run_certified': e.get('certified'),
            }
        runs.append(rec)
    return runs


# ------------------------------------------------------------------- grouping
def group(runs):
    groups = {}
    for r in runs:
        key = (r['dataset'], r['arm'], _fmt_cfg(r))
        g = groups.setdefault(key, {
            'dataset': r['dataset'], 'arm': r['arm'], 'config': _fmt_cfg(r),
            'margin': r['margin'], 'yield_delta': r['yield_delta'],
            'yield_lambda': r['yield_lambda'], 'learn_margin': r['learn_margin'],
            'margin_min': r['margin_min'], 'margin_l1': r['margin_l1'],
            'yield_kind': r.get('yield_kind'), 'init_tag': r.get('init_tag'),
            'lr': r.get('lr'), 'epochs': r.get('epochs'),
            'runs': []})
        g['runs'].append(r)
    for key, g in groups.items():
        rs = sorted(g['runs'], key=lambda r: r['seed'])
        g['n_seeds'] = len(rs)
        g['test_rmse_normalized'] = _ms([r['test_rmse_normalized'] for r in rs])
        g['test_rmse_raw'] = _ms([r['test_rmse_raw'] for r in rs])
        g['per_sigma'] = {}
        for sg in SIGMAS:
            k = '%g' % sg
            e = {}
            for field in ('empirical_yield', 'lambda_min_median', 'rmse_all_mean',
                          'rmse_stable_mean', 'rmse_raw_all_mean', 'refit_rmse_all_mean',
                          'refit_rmse_stable_mean', 'refit_rmse_raw_all_mean',
                          'refit_rmse_raw_stable_mean'):
                e[field] = _ms([r['per_sigma'].get(k, {}).get(field) for r in rs])
            g['per_sigma'][k] = e
    return groups


def attach(groups, cert_map):
    """Attach the per-seed post-hoc certificate / allocation records to groups."""
    for key, g in groups.items():
        rs = sorted(g['runs'], key=lambda r: r['seed'])
        g['cert_slack'] = {}
        g['phi'] = {}
        for kind in KINDS:
            sl, ph = {}, {}
            for sigma in SIGMAS:
                for delta in DELTAS:
                    k = '%g|%g' % (sigma, delta)
                    sl[k] = _ms([(cert_map.get(r['name']) or {}).get('cert_slack', {})
                                 .get(kind, {}).get(k) for r in rs])
                    ph[k] = _ms([(cert_map.get(r['name']) or {}).get('phi', {})
                                 .get(kind, {}).get(k) for r in rs])
                    sl[k]['n_certified'] = int(sum(
                        1 for v in sl[k]['per_seed'] if v is not None and v > 0))
                    sl[k]['certified_all'] = bool(sl[k]['n'] and
                                                 sl[k]['n_certified'] == sl[k]['n'])
            g['cert_slack'][kind] = sl
            g['phi'][kind] = ph
        alloc_fields = ('margin_min', 'margin_mean', 'margin_max', 'margin_std', 'margin_cv',
                        'gamma_min', 'gamma_mean', 'gamma_max', 'gamma_std',
                        'wii_abs_mean', 'wii_abs_max', 'wii_abs_min',
                        'swii_abs_mean', 'swii_abs_max',
                        'lam_min_nominal', 'lam_min_ataa', 'diag_gauss_m_star_0.116')
        alloc = {}
        for f in alloc_fields:
            alloc[f] = _ms([((cert_map.get(r['name']) or {}).get('allocation') or {}).get(f)
                            for r in rs])
        corr_keys = ('m_vs_gamma', 'm_vs_abswii', 'm_vs_gamma_over_abswii', 'm_vs_ataa_ii',
                     'abswii_vs_gamma', 'spearman_m_vs_gamma', 'spearman_m_vs_abswii',
                     'spearman_m_vs_gamma_over_abswii')
        for f in corr_keys:
            alloc[f] = _ms([((cert_map.get(r['name']) or {}).get('allocation') or {})
                            .get('corr', {}).get(f) for r in rs])
        alloc['learn_margin'] = bool(getattr(cert_map.get(rs[0]['name']) or {}, 'allocation', {})
                                     .get('learn_margin', False))
        alloc['per_unit'] = [((cert_map.get(r['name']) or {}).get('allocation') or {})
                             .get('per_unit') for r in rs]
        calib = {}
        for f in ('phi_gauss_proxy', 'q_deficit', 'lam_nom', 'empirical_yield',
                  'max_deficit'):
            calib[f] = _ms([((cert_map.get(r['name']) or {}).get('proxy_calib') or {}).get(f)
                            for r in rs])
        calib['ratio_phi_over_q'] = _ms([
            ((cert_map.get(r['name']) or {}).get('proxy_calib') or {}).get('phi_gauss_proxy') /
            ((cert_map.get(r['name']) or {}).get('proxy_calib') or {}).get('q_deficit')
            if ((cert_map.get(r['name']) or {}).get('proxy_calib') or {}).get('q_deficit')
            else None for r in rs])
        g['proxy_calib'] = calib
        g['allocation'] = alloc
        # phase analysis (arm U only)
        ph = {}
        for sigma in SIGMAS:
            k = '%g' % sigma
            ph[k] = {
                'split2_m_star': _ms([((cert_map.get(r['name']) or {}).get('phase') or {})
                                      .get(k, {}).get('split2_m_star') for r in rs]),
                'diag_gauss_m_star': _ms([((cert_map.get(r['name']) or {}).get('phase') or {})
                                          .get(k, {}).get('diag_gauss_m_star') for r in rs]),
            }
        g['phase'] = ph


# ------------------------------------------------------------------- analyses
def selectivity_analysis(D, sigma=0.116, delta=0.01):
    """Is the learned per-unit margin *selective*?

    For every unit we form the diagonal-only Gaussian requirement of Theorem 1,

        r_i = z * sigma * sqrt(gamma_i^2 + (s_max W_ii)^2),   z = Phi^{-1}(1-delta/n)

    (the same expression the repo's differentiable surrogate uses, with the
    union-bound quantile over the n diagonal coordinates) and compare it with
    the learned margin m_i.
    """
    from scipy.stats import spearmanr
    from scipy.special import ndtri
    n = 32
    z = float(ndtri(1.0 - delta / n))
    out = {'z': z, 'sigma': sigma, 'delta': delta}
    arms = [a for a in ARMS if any(g['arm'] == a for g in D.get('groups', []))]
    for arm in arms:
        rows = []
        for g in D.get('groups', []):
            if g['arm'] != arm:
                continue
            for pu in (g.get('allocation') or {}).get('per_unit') or []:
                if not pu:
                    continue
                rows.append((np.asarray(pu['m'], float), np.asarray(pu['gamma'], float),
                             np.asarray(pu['wii'], float), np.asarray(pu['ataa_ii'], float)))
        rec = {'n_runs': len(rows)}
        if not rows:
            out[arm] = rec
            continue
        m_all = np.concatenate([r[0] for r in rows])
        g_all = np.concatenate([r[1] for r in rows])
        w_all = np.concatenate([np.abs(r[2]) for r in rows])
        a_all = np.concatenate([r[3] for r in rows])
        r_all = z * sigma * np.sqrt(g_all ** 2 + w_all ** 2)
        rec.update({
            'margin_min': float(m_all.min()), 'margin_mean': float(m_all.mean()),
            'margin_max': float(m_all.max()),
            'margin_rel_min': float(m_all.min() / m_all.mean()),
            'margin_rel_max': float(m_all.max() / m_all.mean()),
            'gamma_mean': float(g_all.mean()), 'gamma_max': float(g_all.max()),
            'wii_abs_mean': float(w_all.mean()), 'wii_abs_max': float(w_all.max()),
            'r_mean': float(r_all.mean()), 'r_min': float(r_all.min()),
            'r_max': float(r_all.max()),
            'frac_units_m_ge_r': float(np.mean(m_all >= r_all)),
            'median_m_over_r': float(np.median(m_all / np.maximum(r_all, 1e-12))),
        })
        if float(m_all.std()) > 1e-12:
            rec['corr_m_r'] = float(np.corrcoef(m_all, r_all)[0, 1])
            rec['spearman_m_r'] = float(spearmanr(m_all, r_all).statistic)
            rec['corr_m_gamma'] = float(np.corrcoef(m_all, g_all)[0, 1])
            rec['corr_m_abswii'] = float(np.corrcoef(m_all, w_all)[0, 1])
            rec['corr_m_ataa'] = float(np.corrcoef(m_all, a_all)[0, 1])
            rec['spearman_m_gamma'] = float(spearmanr(m_all, g_all).statistic)
            rec['spearman_m_abswii'] = float(spearmanr(m_all, w_all).statistic)
            cm, sm, cg, cw, ca = [], [], [], [], []
            for m, gam, wii, at in rows:
                if m.std() <= 1e-12:
                    continue
                r = z * sigma * np.sqrt(gam ** 2 + np.abs(wii) ** 2)
                if r.std() > 1e-12:
                    cm.append(float(np.corrcoef(m, r)[0, 1]))
                    sm.append(float(spearmanr(m, r).statistic))
                cg.append(float(np.corrcoef(m, gam)[0, 1]))
                cw.append(float(np.corrcoef(m, np.abs(wii))[0, 1]))
                ca.append(float(np.corrcoef(m, at)[0, 1]))
            rec['corr_m_r_per_run_mean'] = float(np.mean(cm)) if cm else None
            rec['spearman_m_r_per_run_mean'] = float(np.mean(sm)) if sm else None
            rec['corr_m_gamma_per_run_mean'] = float(np.mean(cg)) if cg else None
            rec['corr_m_abswii_per_run_mean'] = float(np.mean(cw)) if cw else None
            rec['corr_m_ataa_per_run_mean'] = float(np.mean(ca)) if ca else None
        out[arm] = rec
    return out


def best_at_yield(groups, ds, arm, sigma, thresh=0.99):
    cands = []
    for g in groups.values():
        if g['dataset'] != ds or g['arm'] != arm:
            continue
        y = g['per_sigma']['%g' % sigma]['empirical_yield']['mean']
        rm = g['test_rmse_raw']['mean']
        rn = g['test_rmse_normalized']['mean']
        if y is None or rm is None:
            continue
        if y >= thresh:
            cands.append({'config': g['config'], 'margin': g['margin'],
                          'yield_delta': g['yield_delta'], 'yield_lambda': g['yield_lambda'],
                          'test_rmse_raw': rm, 'test_rmse_raw_std': g['test_rmse_raw']['std'],
                          'test_rmse_normalized': rn,
                          'test_rmse_normalized_std': g['test_rmse_normalized']['std'],
                          'empirical_yield': y})
    if not cands:
        return None
    cands.sort(key=lambda c: c['test_rmse_raw'])
    return cands[0]


def certified_configs(groups, ds, arm, sigma, delta, kind=CERT_KIND):
    """Configs whose post-hoc certificate slack is > 0 at (sigma, delta)."""
    out = []
    k = '%g|%g' % (sigma, delta)
    for g in groups.values():
        if g['dataset'] != ds or g['arm'] != arm:
            continue
        rec = g['cert_slack'][kind][k]
        if rec['mean'] is None:
            continue
        out.append({'config': g['config'], 'margin': g['margin'],
                    'yield_delta': g['yield_delta'], 'yield_lambda': g['yield_lambda'],
                    'slack_mean': rec['mean'], 'slack_std': rec['std'],
                    'n_certified': rec['n_certified'], 'n_seeds': rec['n'],
                    'certified_all': rec['certified_all'],
                    'phi_mean': g['phi'][kind][k]['mean'],
                    'test_rmse_raw': g['test_rmse_raw']['mean'],
                    'test_rmse_raw_std': g['test_rmse_raw']['std'],
                    'test_rmse_normalized': g['test_rmse_normalized']['mean'],
                    'empirical_yield': g['per_sigma']['%g' % sigma]['empirical_yield']['mean'],
                    'die_rmse_refit_raw': g['per_sigma']['%g' % sigma]
                    ['refit_rmse_raw_all_mean']['mean']})
    out.sort(key=lambda c: c['test_rmse_raw'])
    return out


def pareto_front(points):
    """points: list of dicts with 'yield' and 'rmse' (lower rmse is better)."""
    front = []
    for p in points:
        dominated = any((q['yield'] >= p['yield'] and q['rmse'] <= p['rmse'] and
                         (q['yield'] > p['yield'] or q['rmse'] < p['rmse']))
                        for q in points)
        if not dominated:
            front.append(p)
    return front


def dominance_analysis(groups, ds, sigma):
    """Does arm Y Pareto-dominate arm U (and vice versa) at this sigma?"""
    def pts(arm):
        out = []
        for g in groups.values():
            if g['dataset'] != ds or g['arm'] != arm:
                continue
            y = g['per_sigma']['%g' % sigma]['empirical_yield']['mean']
            r = g['test_rmse_raw']['mean']
            if y is None or r is None:
                continue
            out.append({'config': g['config'], 'arm': arm, 'yield': y, 'rmse': r,
                        'margin': g['margin'], 'yield_delta': g['yield_delta'],
                        'yield_lambda': g['yield_lambda']})
        return out
    u, y = pts('U'), pts('Y')
    def dominates(a, b):   # a dominates b ?
        return (a['yield'] >= b['yield'] and a['rmse'] <= b['rmse'] and
                (a['yield'] > b['yield'] or a['rmse'] < b['rmse']))
    rows = []
    for bu in u:
        dom = [by for by in y if dominates(by, bu)]
        rows.append({'arm': 'U', 'config': bu['config'], 'yield': bu['yield'],
                     'test_rmse_raw': bu['rmse'],
                     'dominated_by_Y': bool(dom),
                     'dominating_Y': sorted([d['config'] for d in dom]),
                     'best_Y_for_U': (min(dom, key=lambda d: d['rmse'])['config'] if dom else None)})
    for by in y:
        dom = [bu for bu in u if dominates(bu, by)]
        rows.append({'arm': 'Y', 'config': by['config'], 'yield': by['yield'],
                     'test_rmse_raw': by['rmse'],
                     'dominated_by_U': bool(dom),
                     'dominating_U': sorted([d['config'] for d in dom])})
    allpts = u + y
    front = pareto_front(allpts)
    return {'rows': rows,
            'front': [{'arm': p['arm'], 'config': p['config'], 'yield': p['yield'],
                       'test_rmse_raw': p['rmse']} for p in front],
            'Y_dominates_U_entirely': bool(u) and all(r.get('dominated_by_Y') for r in rows
                                                      if r['arm'] == 'U'),
            'U_dominates_Y_entirely': bool(y) and all(r.get('dominated_by_U') for r in rows
                                                      if r['arm'] == 'Y')}


def dominance_all(groups, ds, sigma, arms=ARMS):
    """Pareto dominance between every pair of arms at one sigma.

    A configuration ``a`` dominates ``b`` when it has a **higher** empirical
    yield and a **lower** nominal test RMSE (raw) than ``b``.
    """
    def pts(arm):
        out = []
        for g in groups.values():
            if g['dataset'] != ds or g['arm'] != arm:
                continue
            y = g['per_sigma']['%g' % sigma]['empirical_yield']['mean']
            r = g['test_rmse_raw']['mean']
            if y is None or r is None:
                continue
            out.append({'config': g['config'], 'arm': arm, 'yield': y, 'rmse': r,
                        'margin': g['margin'], 'yield_delta': g['yield_delta'],
                        'yield_lambda': g['yield_lambda']})
        return out

    P = {a: pts(a) for a in arms}

    def dom(a, b):
        return (a['yield'] >= b['yield'] and a['rmse'] <= b['rmse'] and
                (a['yield'] > b['yield'] or a['rmse'] < b['rmse']))

    out = {'arms': [a for a in arms if P[a]], 'pair': {}, 'rows': []}
    allpts = [p for a in out['arms'] for p in P[a]]
    out['front'] = [{'arm': p['arm'], 'config': p['config'], 'yield': p['yield'],
                     'test_rmse_raw': p['rmse']} for p in pareto_front(allpts)]
    for a in out['arms']:
        for b in out['arms']:
            if a == b:
                continue
            doms = [(pa, pb) for pb in P[b] for pa in P[a] if dom(pa, pb)]
            n_dom = len(set(id(pb) for pa, pb in doms))
            out['pair']['%s>%s' % (a, b)] = {
                'a_dominates_b_all': bool(P[b]) and n_dom == len(P[b]),
                'a_dominates_b_any': bool(n_dom),
                'n_b_dominated': n_dom, 'n_b': len(P[b]),
                'a_dominates_b_configs': sorted(set(pa['config'] for pa, pb in doms)),
                'b_configs_dominated': sorted(set(pb['config'] for pa, pb in doms)),
            }
    for a in out['arms']:
        for p in P[a]:
            d = sorted(set(q['config'] for q in P.get('U', []) if dom(q, p)))
            out['rows'].append({'arm': a, 'config': p['config'], 'yield': p['yield'],
                                'test_rmse_raw': p['rmse'],
                                'dominated_by_U': bool(d), 'dominating_U': d})
    return out


def phase_transition(groups, ds, sigma):
    """Empirical yield-0.5 crossing for arm U + certificate predictions."""
    us = sorted([g for g in groups.values() if g['dataset'] == ds and g['arm'] == 'U'],
                key=lambda g: g['margin'])
    ms = [g['margin'] for g in us]
    ylds = [g['per_sigma']['%g' % sigma]['empirical_yield']['mean'] for g in us]
    res = {'margins': ms, 'yields': ylds}

    def cross(level):
        pairs = [(m, y) for m, y in zip(ms, ylds) if y is not None]
        if not pairs:
            return None
        if pairs[0][1] >= level:
            return '<%g' % pairs[0][0]
        if max(p[1] for p in pairs) < level:
            return None
        for i in range(len(pairs) - 1):
            y0, y1 = pairs[i][1], pairs[i + 1][1]
            if y0 <= level <= y1:
                if y1 == y0:
                    return pairs[i][0]
                t = (level - y0) / (y1 - y0)
                return pairs[i][0] + t * (pairs[i + 1][0] - pairs[i][0])
        return None
    res['empirical_cross_0.5'] = cross(0.5)
    res['empirical_cross_0.9'] = cross(0.9)
    res['empirical_cross_0.99'] = cross(0.99)
    cert, gauss = [], []
    for g in us:
        p = g['phase']['%g' % sigma]
        if p['split2_m_star']['mean'] is not None:
            cert.append(p['split2_m_star']['mean'])
        if p['diag_gauss_m_star']['mean'] is not None:
            gauss.append(p['diag_gauss_m_star']['mean'])
    res['split2_m_star'] = _ms(cert)
    res['diag_gauss_m_star'] = _ms(gauss)
    return res


# -------------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def make_figures(groups, out_dir):
    plt = _style()
    from matplotlib.lines import Line2D
    datasets = sorted(set(g['dataset'] for g in groups.values()))
    figs = []
    for ds in datasets:
        # ---------------- figure 1: nominal test RMSE vs empirical yield
        fig, axes = plt.subplots(1, len(SIGMAS), figsize=(4.6 * len(SIGMAS), 4.6),
                                 squeeze=False)
        for ci, sigma in enumerate(SIGMAS):
            ax = axes[0][ci]
            sg = '%g' % sigma
            ug = sorted([g for g in groups.values() if g['dataset'] == ds and g['arm'] == 'U'],
                        key=lambda g: g['margin'])
            ux, uy, uxs, uys, ulab = [], [], [], [], []
            for g in ug:
                y = g['per_sigma'][sg]['empirical_yield']['mean']
                r = g['test_rmse_raw']['mean']
                if y is None or r is None:
                    continue
                ux.append(y); uy.append(r)
                uxs.append(g['per_sigma'][sg]['empirical_yield']['std'] or 0.)
                uys.append(g['test_rmse_raw']['std'] or 0.)
                ulab.append('m=%g' % g['margin'])
            if ux:
                ax.errorbar(ux, uy, xerr=uxs, yerr=uys, fmt='o-', color='tab:blue',
                            capsize=3, lw=1.6, ms=6, label='arm U (uniform margin)')
                ax.plot(ux, uy, '-', color='tab:blue', alpha=.6, zorder=2)
                # certified arm-U points (split2, delta = 0.01)
                cx, cy = [], []
                for g in ug:
                    rec = g['cert_slack'][CERT_KIND]['%s|%g' % (sg, CANONICAL_DELTA)]
                    y = g['per_sigma'][sg]['empirical_yield']['mean']
                    r = g['test_rmse_raw']['mean']
                    if y is None or r is None or not rec['certified_all']:
                        continue
                    cx.append(y); cy.append(r)
                if cx:
                    ax.plot(cx, cy, 'o', mfc='none', mec='k', mew=1.8, ms=13, ls='none',
                            zorder=5, label='split2-certified')
            # arm Y markers, colour = delta, shape = lambda
            yg = [g for g in groups.values() if g['dataset'] == ds and g['arm'] == 'Y']
            deltas = sorted(set(g['yield_delta'] for g in yg if g['yield_delta'] is not None))
            lams = sorted(set(g['yield_lambda'] for g in yg if g['yield_lambda']))
            cmap = plt.get_cmap('viridis')
            markers = {'0.1': 'o', '1.0': 's'}
            yg = sorted(yg, key=lambda g: (g['yield_delta'] or 0, g['yield_lambda'] or 0))
            for gi, g in enumerate(yg):
                y = g['per_sigma'][sg]['empirical_yield']['mean']
                r = g['test_rmse_raw']['mean']
                if y is None or r is None:
                    continue
                di = deltas.index(g['yield_delta']) if g['yield_delta'] in deltas else 0
                li = lams.index(g['yield_lambda']) if g['yield_lambda'] in lams else 0
                col = cmap(di / max(1, len(deltas) - 1))
                mk = markers.get('%g' % g['yield_lambda'], 'o')
                # tiny horizontal offset: all arm-Y yields sit at 1.0, so the six
                # configurations would otherwise be drawn on top of each other
                xj = y + JIT * (gi - (len(yg) - 1) / 2.0) / max(1, len(yg) - 1) * 2.0
                ax.errorbar(xj, r, xerr=g['per_sigma'][sg]['empirical_yield']['std'] or 0.,
                            yerr=g['test_rmse_raw']['std'] or 0., fmt=mk, color=col,
                            ls='none', capsize=3, ms=8, mec='0.35', mew=.8, zorder=4)
                rec = g['cert_slack'][CERT_KIND]['%s|%g' % (sg, g['yield_delta'])]
                if rec['certified_all']:
                    ax.plot([xj], [r], mk, mfc='none', mec='k', mew=1.8, ms=14, ls='none',
                            zorder=5)
            # round-2 arms: one colour / marker per arm
            for arm, col, mk in R2_STYLE:
                rg = sorted([g for g in groups.values()
                             if g['dataset'] == ds and g['arm'] == arm],
                            key=lambda g: (g.get('init_tag') or '', g['yield_delta'] or 0,
                                           g['yield_lambda'] or 0))
                for gi, g in enumerate(rg):
                    y = g['per_sigma'][sg]['empirical_yield']['mean']
                    r = g['test_rmse_raw']['mean']
                    if y is None or r is None:
                        continue
                    xj = y + JIT * (gi - (len(rg) - 1) / 2.0) / max(1, len(rg) - 1) * 2.0
                    ax.errorbar(xj, r, xerr=g['per_sigma'][sg]['empirical_yield']['std'] or 0.,
                                yerr=g['test_rmse_raw']['std'] or 0., fmt=mk, color=col,
                                ls='none', capsize=3, ms=8, mec='0.35', mew=.8, zorder=4)
                    rec = g['cert_slack'][CERT_KIND]['%s|%g' % (sg, g['yield_delta'])]
                    if rec['certified_all']:
                        ax.plot([xj], [r], mk, mfc='none', mec='k', mew=1.8, ms=14, ls='none',
                                zorder=5)
            # annotate the arm-U line with its margin
            for g in ug:
                y = g['per_sigma'][sg]['empirical_yield']['mean']
                r = g['test_rmse_raw']['mean']
                if y is None or r is None:
                    continue
                ax.annotate('m=%g' % g['margin'], (y, r), textcoords='offset points',
                            xytext=(6, -10), fontsize=6.5, color='tab:blue')
            ax.set_title('%s   sigma=%g' % (ds, sigma))
            ax.set_xlabel('empirical 1000-die stability yield')
            ax.set_ylabel('nominal test RMSE (raw)')
            ax.grid(alpha=.3)
            ax.set_xlim(-0.06, 1.06)
            if ci == 0:
                ax.legend(fontsize=8, loc='best')
        handles = [Line2D([], [], color='tab:blue', marker='o', lw=1.6,
                          label='arm U (uniform scalar margin)'),
                   Line2D([], [], color='0.3', marker='o', ls='none', ms=14, mfc='none',
                          mec='k', mew=1.8, label='split2-certified (delta: own for arm Y, 0.01 for arm U)')]
        for arm, col, mk in R2_STYLE:
            if not any(g['arm'] == arm for g in groups.values()):
                continue
            handles.append(Line2D([], [], color=col, marker=mk, ls='none',
                                  label='arm %s (round 2)' % arm))
        for di, d in enumerate(sorted(set(g['yield_delta'] for g in groups.values()
                                          if g['arm'] == 'Y' and g['yield_delta'] is not None))):
            handles.append(Line2D([], [], color=plt.get_cmap('viridis')(
                di / max(1, len(set(g['yield_delta'] for g in groups.values()
                                    if g['arm'] == 'Y' and g['yield_delta'] is not None)) - 1)),
                marker='o', ls='none', label='arm Y delta=%g' % d))
        for l in sorted(set(g['yield_lambda'] for g in groups.values()
                            if g['arm'] == 'Y' and g['yield_lambda'])):
            handles.append(Line2D([], [], color='0.45', marker=markers.get('%g' % l, 'o'),
                                  ls='none', label='arm Y lambda=%g' % l))
        fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8,
                   bbox_to_anchor=(.5, -0.06))
        fig.suptitle('%s: yield vs nominal accuracy (arm U = uniform margin, '
                     'arm Y = learnable per-unit margin + yield certificate, '
                     'Y2a/Y2b = round-2 fine-tunes of arm U, Y2c = round-2 from scratch).  '
                     'Markers are offset horizontally by at most +-0.012 for '
                     'visibility (their yields coincide).' % ds, y=1.03)
        path = os.path.join(out_dir, 'pareto_%s.png' % ds)
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches='tight')
        plt.close(fig)
        figs.append(path)

        # ---------------- figure 2: die-mean RMSE after refit
        fig, axes = plt.subplots(1, len(SIGMAS), figsize=(4.6 * len(SIGMAS), 4.6),
                                 squeeze=False)
        for ci, sigma in enumerate(SIGMAS):
            ax = axes[0][ci]
            sg = '%g' % sigma
            for arm, col, mk in (('U', 'tab:blue', 'o'), ('Y', 'tab:green', 's')) + tuple(
                    (a, c, m) for a, c, m in R2_STYLE):
                sel = sorted([g for g in groups.values() if g['dataset'] == ds and g['arm'] == arm],
                             key=lambda g: (g['margin'] if arm == 'U'
                                            else (g.get('init_tag') or '', g['yield_delta'] or 0,
                                                  g['yield_lambda'] or 0)))
                pre_x, pre_y, pre_e = [], [], []
                post_x, post_y, post_e = [], [], []
                for g in sel:
                    e = g['per_sigma'][sg]
                    y = e['empirical_yield']['mean']
                    r1 = e['rmse_raw_all_mean']['mean']
                    r2 = e['refit_rmse_raw_all_mean']['mean']
                    if y is None:
                        continue
                    if r1 is not None:
                        pre_x.append(y); pre_y.append(r1)
                        pre_e.append(e['rmse_raw_all_mean']['std'] or 0.)
                    if r2 is not None:
                        post_x.append(y); post_y.append(r2)
                        post_e.append(e['refit_rmse_raw_all_mean']['std'] or 0.)
                if pre_x:
                    ax.errorbar(pre_x, pre_y, yerr=pre_e, marker=mk, color=col, ls='-',
                                alpha=.8, capsize=3, label='arm %s: die RMSE, no refit' % arm)
                if post_x:
                    ax.errorbar(post_x, post_y, yerr=post_e, marker=mk, color=col, ls='--',
                                alpha=.8, capsize=3, label='arm %s: die RMSE, after refit' % arm)
            ax.set_title('%s   sigma=%g' % (ds, sigma))
            ax.set_xlabel('empirical 1000-die stability yield')
            ax.set_ylabel('die-mean test RMSE (raw)')
            ax.grid(alpha=.3)
            if ci == 0:
                ax.legend(fontsize=8, loc='best')
        fig.suptitle('%s: die-mean test RMSE after the per-die readout refit' % ds, y=1.02)
        path = os.path.join(out_dir, 'pareto_refit_%s.png' % ds)
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches='tight')
        plt.close(fig)
        figs.append(path)
    return figs


# ---------------------------------------------------------------------- main
def groups_from_summary(S):
    """Rebuild the group dicts from a previously written summary.json."""
    groups = {}
    for ds, D in S.get('datasets', {}).items():
        for g in D.get('groups', []):
            key = (g['dataset'], g['arm'], g['config'])
            groups[key] = g
    return groups


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--no-figures', action='store_true')
    ap.add_argument('--figures-only', action='store_true',
                    help='rebuild the figures from an existing summary.json')
    ap.add_argument('--post-only', action='store_true',
                    help='recompute the summary-level analyses (selectivity) from summary.json')
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.post_only:
        out_json = os.path.join(RUN_DIR, 'summary.json')
        S = json.load(open(out_json))
        for ds, D in S.get('datasets', {}).items():
            D['selectivity'] = selectivity_analysis(D)
        with open(out_json, 'w') as f:
            json.dump(S, f, indent=2, default=float)
        print('[aggregate] updated %s' % out_json, flush=True)
        return 0
    if args.figures_only:
        S = json.load(open(os.path.join(RUN_DIR, 'summary.json')))
        groups = groups_from_summary(S)
        for p in make_figures(groups, RUN_DIR):
            print('[aggregate] wrote %s' % p, flush=True)
        return 0

    runs = collect_runs()
    print('[aggregate] %d run json files found' % len(runs), flush=True)
    cert_map = {}
    names = [r['name'] for r in runs
             if os.path.exists(os.path.join(CKPT_DIR, r['name'] + '.pt'))]
    print('[aggregate] %d checkpoints to re-certify' % len(names), flush=True)
    if names:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, rec in enumerate(ex.map(cert_worker, names)):
                cert_map[rec['name']] = rec
                if rec.get('errors'):
                    print('[aggregate] %s: %d errors (first: %s)' %
                          (rec['name'], len(rec['errors']), rec['errors'][0]), flush=True)
                if (i + 1) % 10 == 0:
                    print('[aggregate] %d/%d checkpoints (%.1f min)' %
                          (i + 1, len(names), (time.time() - t0) / 60), flush=True)
    groups = group(runs)
    attach(groups, cert_map)

    summary = {'generated': sorted(r['name'] for r in runs),
               'kinds': KINDS, 'cert_kind': CERT_KIND, 'phase_delta': PHASE_DELTA,
               'sigmas': SIGMAS, 'deltas': DELTAS,
               'margin_grid': MGRID, 'mlp_reference': MLP_REFERENCE,
               'datasets': {}}
    try:
        summary['sweep_config'] = json.load(open(os.path.join(RUN_DIR, 'jobs.json')))
        summary['sweep_config'].pop('jobs', None)
    except Exception:
        summary['sweep_config'] = {}

    for ds in sorted(set(g['dataset'] for g in groups.values())):
        arms = [a for a in ARMS
                if any(g['dataset'] == ds and g['arm'] == a for g in groups.values())]
        d = {'groups': [groups[k] for k in sorted(groups.keys())
                        if groups[k]['dataset'] == ds],
             'mlp_reference': MLP_REFERENCE.get(ds, []),
             'arms': arms,
             'best_at_yield': {}, 'certified': {}, 'dominance': {}, 'phase': {},
             'dominance_all': {}, 'margin_allocation': {}}
        for sigma in SIGMAS:
            k = '%g' % sigma
            d['best_at_yield'][k] = {}
            d['certified'][k] = {}
            for arm in arms:
                d['best_at_yield'][k][arm] = best_at_yield(groups, ds, arm, sigma, 0.99)
                d['certified'][k][arm] = {
                    'delta_%g' % delta: certified_configs(groups, ds, arm, sigma, delta)
                    for delta in DELTAS}
            d['dominance'][k] = dominance_analysis(groups, ds, sigma)
            d['dominance_all'][k] = dominance_all(groups, ds, sigma, arms)
            d['phase'][k] = phase_transition(groups, ds, sigma)
        for arm in arms:
            vals = {}
            for g in d['groups']:
                if g['arm'] != arm:
                    continue
                for k, v in (g.get('allocation') or {}).items():
                    if k == 'per_unit' or not isinstance(v, dict):
                        continue
                    vals.setdefault(k, []).extend(v.get('per_seed') or [])
            d['margin_allocation'][arm] = {k: _ms(v) for k, v in vals.items()}
        d['selectivity'] = selectivity_analysis(d)
        summary['datasets'][ds] = d

    out_json = os.path.join(RUN_DIR, 'summary.json')
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2, default=float)
    print('[aggregate] wrote %s (%.1f min)' % (out_json, (time.time() - t0) / 60), flush=True)
    if not args.no_figures:
        for p in make_figures(groups, RUN_DIR):
            print('[aggregate] wrote %s' % p, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
