#!/usr/bin/env python
"""Post-hoc aggregation of the yield-vs-accuracy Pareto sweep (Claim 1, Step 1B).

Reads every ``runs/pareto/<name>.json`` produced by ``runs/pareto/launch.py``,
recomputes the yield certificates *post hoc* from the saved checkpoints (for
every bound kind that ``cmos_mondeq/yield_bound`` offers at aggregation time),
and writes

  * ``runs/pareto/summary.json``   - the machine-readable aggregate
  * ``runs/pareto/pareto_<dataset>.png`` - one figure per dataset

Figure layout (2 rows x 4 columns, one column per mismatch sigma):
  row 0: nominal test RMSE vs empirical 1000-die stability yield
  row 1: die-mean test RMSE before / after the per-die readout refit vs yield
Arm U (uniform scalar margin) is a line over the margin; arm Y (learnable
per-unit margin + yield certificate) is a scatter of points.  Error bars are
the population std over the seeds.
"""
import argparse
import json
import os
import re
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RUN_DIR = os.path.join(ROOT, 'runs', 'pareto')
CKPT_DIR = os.path.join(RUN_DIR, 'ckpt')

SIGMAS = [0.07, 0.116, 0.15, 0.20]
DELTAS = [0.05, 0.01, 0.001]
NON_CERTIFIED = {'proxy', 'bvh'}
PREFERRED_KINDS = ['split', 'gaussian_taylor', 'worstcase_spectral']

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


def discover_kinds():
    """Every bound kind that yield_bound offers right now (including new ones)."""
    kinds = set(['split', 'bernstein', 'gaussian_taylor', 'worstcase_spectral',
                 'worstcase_frobenius', 'proxy', 'bvh'])
    try:
        import inspect
        import re as _re
        from cmos_mondeq import yield_bound as yb
        src = inspect.getsource(yb)
        for m in _re.finditer(r"allowed\s*=\s*\{([^}]*)\}", src):
            kinds |= set(_re.findall(r"['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]", m.group(1)))
        for _name, obj in vars(yb).items():
            if _name.startswith('_') or not isinstance(obj, dict):
                continue
            for k in obj:
                if isinstance(k, str) and re.match(r'^[a-z][a-z0-9_]*$', k):
                    kinds.add(k)
    except Exception:
        pass
    kinds = sorted(k for k in kinds if re.match(r'^[a-z][a-z0-9_]*$', k))
    return kinds


def _load_model(ckpt_path):
    import inspect
    import torch
    from cmos_mondeq.model import CMOSMonDEQ
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = dict(ck.get('model_config') or {})
    cfg.setdefault('learn_margin', False)
    cfg.setdefault('margin_min', 0.0)
    # keep only keys the constructor accepts (older/newer checkpoints may carry
    # extra training-only entries)
    allowed = set(inspect.signature(CMOSMonDEQ.__init__).parameters)
    cfg = {k: v for k, v in cfg.items() if k in allowed}
    model = CMOSMonDEQ(**cfg)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck


def cert_worker(name):
    """Post-hoc certificates + margin allocation for one checkpoint."""
    import torch
    torch.set_num_threads(1)
    out = {'name': name, 'certificates': {}, 'allocation': {}, 'errors': []}
    path = os.path.join(CKPT_DIR, name + '.pt')
    try:
        model, ck = _load_model(path)
    except Exception as exc:
        out['errors'].append('load: %s' % exc)
        return out
    from cmos_mondeq import yield_bound as yb
    for kind in discover_kinds():
        out['certificates'][kind] = {}
        for sigma in SIGMAS:
            for delta in DELTAS:
                key = '%g|%g' % (sigma, delta)
                try:
                    m = yb.yield_margin(model, sigma, delta, leak_sigma=sigma, kind=kind)
                    out['certificates'][kind][key] = float(m)
                except Exception as exc:
                    out['certificates'][kind][key] = None
                    out['errors'].append('%s s=%g d=%g: %s' % (kind, sigma, delta, exc))
    with torch.no_grad():
        mv = model.margin_vector.detach().double()
        g = model.gamma.detach().double()
        W = model.matrix().detach().double()
        diag = torch.diagonal(W)
        out['allocation'] = {
            'margin_min': float(mv.min()), 'margin_mean': float(mv.mean()),
            'margin_max': float(mv.max()), 'margin_std': float(mv.std(unbiased=False)),
            'margin_per_unit': [float(x) for x in mv],
            'gamma_min': float(g.min()), 'gamma_mean': float(g.mean()), 'gamma_max': float(g.max()),
            'wii_abs_mean': float(diag.abs().mean()), 'wii_abs_max': float(diag.abs().max()),
            'learn_margin': bool(getattr(model, 'learn_margin', False)),
            'margin_min_floor': float(getattr(model, 'margin_min', 0.0)),
        }
    return out


def _get(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default


def collect_runs():
    """Load every finished run json + its post-hoc certificate record."""
    runs = []
    certs = {}
    if not os.path.isdir(RUN_DIR):
        return runs, certs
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
            'arm': name.split('_')[0],
            'margin': a.get('margin'), 'learn_margin': bool(a.get('learn_margin', False)),
            'margin_min': a.get('margin_min', 0.0), 'margin_l1': a.get('margin_l1', 0.0),
            'yield_lambda': a.get('yield_lambda', 0.0), 'yield_delta': a.get('yield_delta'),
            'yield_kind': a.get('yield_kind'),
            'lr': a.get('lr'), 'epochs': a.get('epochs'),
            'test_rmse_normalized': s.get('test_rmse_normalized'),
            'test_rmse_raw': s.get('test_rmse_raw'),
            'best_val_rmse_normalized': s.get('best_val_rmse_normalized'),
            'wall_time_sec': s.get('wall_time_sec'),
            'per_sigma': {}, 'certificates': {}, 'allocation': {},
        }
        de = s.get('die_evaluation') or {}
        for sg in SIGMAS:
            e = de.get('%g' % sg) or de.get(str(sg))
            if e is None:
                continue
            rec['per_sigma']['%g' % sg] = {
                'empirical_yield': e.get('empirical_yield'),
                'n_stable': e.get('n_stable'), 'n_dies': e.get('n_dies'),
                'lambda_min_median': e.get('lambda_min_median'),
                'lambda_min_q05': e.get('lambda_min_q05'),
                'rmse_all_mean': _get(e, 'rmse_normalized_all', default={}).get('mean'),
                'rmse_stable_mean': _get(e, 'rmse_normalized_stable', default={}).get('mean'),
                'rmse_raw_all_mean': _get(e, 'rmse_raw_all', default={}).get('mean'),
                'refit_rmse_all_mean': _get(e, 'refit_rmse_normalized_all', default={}).get('mean'),
                'refit_rmse_stable_mean': _get(e, 'refit_rmse_normalized_stable', default={}).get('mean'),
                'refit_rmse_raw_all_mean': _get(e, 'refit_rmse_raw_all', default={}).get('mean'),
                'cap_hit_samples': e.get('cap_hit_samples'),
                'nonconverged_samples': e.get('nonconverged_samples'),
                'in_run_certified': e.get('certified'),
            }
        runs.append(rec)
        certs[name] = os.path.join(CKPT_DIR, name + '.pt')
    return runs, certs


def _ms(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return {'mean': None, 'std': None, 'n': 0, 'per_seed': []}
    return {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'n': len(vals),
            'per_seed': [float(v) for v in vals]}


def group(runs):
    """Group runs by (dataset, arm, config) and aggregate over the seeds."""
    out = {}
    for r in runs:
        ds = r['dataset']
        arm = r['arm']
        if arm == 'U':
            cfg = 'm%g' % r['margin']
        else:
            cfg = 'd%g_l%g' % (r['yield_delta'], r['yield_lambda'])
        key = (ds, arm, cfg)
        g = out.setdefault(key, {'dataset': ds, 'arm': arm, 'config': cfg, 'runs': [],
                                  'margin': r['margin'], 'yield_delta': r['yield_delta'],
                                  'yield_lambda': r['yield_lambda'], 'learn_margin': r['learn_margin']})
        g['runs'].append(r)
    for key, g in out.items():
        rs = g['runs']
        g['n_seeds'] = len(rs)
        g['test_rmse_normalized'] = _ms([r['test_rmse_normalized'] for r in rs])
        g['test_rmse_raw'] = _ms([r['test_rmse_raw'] for r in rs])
        g['per_sigma'] = {}
        for sg in SIGMAS:
            k = '%g' % sg
            e = {'empirical_yield': _ms([r['per_sigma'].get(k, {}).get('empirical_yield') for r in rs]),
                 'lambda_min_median': _ms([r['per_sigma'].get(k, {}).get('lambda_min_median') for r in rs]),
                 'rmse_all_mean': _ms([r['per_sigma'].get(k, {}).get('rmse_all_mean') for r in rs]),
                 'rmse_stable_mean': _ms([r['per_sigma'].get(k, {}).get('rmse_stable_mean') for r in rs]),
                 'refit_rmse_all_mean': _ms([r['per_sigma'].get(k, {}).get('refit_rmse_all_mean') for r in rs]),
                 'refit_rmse_stable_mean': _ms([r['per_sigma'].get(k, {}).get('refit_rmse_stable_mean') for r in rs])}
            g['per_sigma'][k] = e
        # post-hoc certificates (mean/std over seeds) per kind
        g['certificates'] = {}
        for kind, per in (g.get('_certs') or {}).items():
            pass
    return out


def attach_certificates(groups, cert_map):
    """Fill group['certificates'] from the per-run post-hoc certificate records."""
    for key, g in groups.items():
        kinds = {}
        for r in g['runs']:
            c = cert_map.get(r['name']) or {}
            for kind, per in (c.get('certificates') or {}).items():
                kinds.setdefault(kind, {})
                for k, v in per.items():
                    kinds[kind].setdefault(k, []).append(v)
        out = {}
        for kind, per in kinds.items():
            out[kind] = {k: _ms(v) for k, v in per.items()}
        g['certificates'] = out
        alloc = {}
        for r in g['runs']:
            a = (cert_map.get(r['name']) or {}).get('allocation') or {}
            for k, v in a.items():
                if k == 'margin_per_unit':
                    continue
                alloc.setdefault(k, []).append(v)
        g['allocation'] = {k: _ms(v) for k, v in alloc.items()}
        g['allocation']['margin_per_unit'] = [
            (cert_map.get(r['name']) or {}).get('allocation', {}).get('margin_per_unit') for r in g['runs']]


def best_at_yield(groups, ds, arm, sigma=0.116, thresh=0.99):
    """Best (lowest) nominal test RMSE among configs whose mean empirical yield >= thresh."""
    cands = []
    for key, g in groups.items():
        if g['dataset'] != ds or g['arm'] != arm:
            continue
        y = g['per_sigma']['%g' % sigma]['empirical_yield']['mean']
        rm = g['test_rmse_normalized']['mean']
        if y is None or rm is None:
            continue
        if y >= thresh:
            cands.append((rm, g['config'], y, g['test_rmse_normalized']['std']))
    if not cands:
        return None
    cands.sort()
    rm, cfg, y, sd = cands[0]
    return {'config': cfg, 'test_rmse_normalized': rm, 'test_rmse_normalized_std': sd,
            'empirical_yield': y}


def pareto_front(groups, ds, arm, sigma=0.116):
    """Configs on the (yield, -RMSE) Pareto front (higher yield AND lower RMSE)."""
    pts = []
    for key, g in groups.items():
        if g['dataset'] != ds or g['arm'] != arm:
            continue
        y = g['per_sigma']['%g' % sigma]['empirical_yield']['mean']
        rm = g['test_rmse_normalized']['mean']
        if y is None or rm is None:
            continue
        pts.append((g['config'], y, rm))
    front = []
    for c, y, rm in pts:
        dominated = any((y2 >= y and rm2 <= rm and (y2 > y or rm2 < rm)) for _c2, y2, rm2 in pts)
        if not dominated:
            front.append({'config': c, 'empirical_yield': y, 'test_rmse_normalized': rm})
    return front


def make_figures(groups, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    datasets = sorted(set(g['dataset'] for g in groups.values()))
    figs = []
    for ds in datasets:
        fig, axes = plt.subplots(2, len(SIGMAS), figsize=(5.0 * len(SIGMAS), 9.0), squeeze=False)
        for ci, sigma in enumerate(SIGMAS):
            sg_key = '%g' % sigma
            ax0 = axes[0][ci]
            ax1 = axes[1][ci]
            # ---- arm U: line over the uniform margins
            ug = sorted([g for g in groups.values() if g['dataset'] == ds and g['arm'] == 'U'],
                        key=lambda g: g['margin'])
            ux, uy, uxs, uys = [], [], [], []
            for g in ug:
                y = g['per_sigma'][sg_key]['empirical_yield']['mean']
                rm = g['test_rmse_normalized']['mean']
                if y is None or rm is None:
                    continue
                ux.append(y); uy.append(rm)
                uxs.append(g['per_sigma'][sg_key]['empirical_yield']['std'] or 0.)
                uys.append(g['test_rmse_normalized']['std'] or 0.)
            if ux:
                ax0.errorbar(ux, uy, xerr=uxs, yerr=uys, marker='o', color='tab:blue',
                             capsize=3, label='arm U (uniform margin)', zorder=3)
                ax0.plot(ux, uy, '-', color='tab:blue', alpha=.6, zorder=2)
            # ---- arm Y: scatter
            yg = [g for g in groups.values() if g['dataset'] == ds and g['arm'] == 'Y']
            deltas = sorted(set(g['yield_delta'] for g in yg if g['yield_delta'] is not None))
            lams = sorted(set(g['yield_lambda'] for g in yg if g['yield_lambda']))
            cmap = plt.get_cmap('viridis')
            markers = ['o', 's', '^', 'D', 'v', 'P']
            for gi, g in enumerate(yg):
                y = g['per_sigma'][sg_key]['empirical_yield']['mean']
                rm = g['test_rmse_normalized']['mean']
                if y is None or rm is None:
                    continue
                di = deltas.index(g['yield_delta']) if g['yield_delta'] in deltas else 0
                li = lams.index(g['yield_lambda']) if g['yield_lambda'] in lams else 0
                col = cmap(di / max(1, len(deltas) - 1))
                mk = markers[li % len(markers)]
                ax0.errorbar(y, rm, xerr=g['per_sigma'][sg_key]['empirical_yield']['std'] or 0.,
                             yerr=g['test_rmse_normalized']['std'] or 0., marker=mk, color=col,
                             ls='none', capsize=3, zorder=4,
                             label=('arm Y (learnable margin)' if (gi == 0) else None))
            ax0.set_title('%s   sigma=%g' % (ds, sigma))
            ax0.set_xlabel('empirical 1000-die stability yield')
            ax0.set_ylabel('nominal test RMSE (normalized)')
            ax0.grid(alpha=.3)
            # ---- row 1: die RMSE before / after refit
            for arm, col, mk in (('U', 'tab:blue', 'o'), ('Y', 'tab:green', 's')):
                pts_x, pts_y, pts_x2, pts_y2, pts_es = [], [], [], [], []
                sel = sorted([g for g in groups.values() if g['dataset'] == ds and g['arm'] == arm],
                             key=lambda g: (g['margin'] if arm == 'U' else (g['yield_delta'] or 0, g['yield_lambda'] or 0)))
                for g in sel:
                    e = g['per_sigma'][sg_key]
                    y = e['empirical_yield']['mean']
                    r1 = e['rmse_all_mean']['mean']
                    r2 = e['refit_rmse_all_mean']['mean']
                    if y is None:
                        continue
                    if r1 is not None:
                        pts_x.append(y); pts_y.append(r1); pts_es.append(e['rmse_all_mean']['std'] or 0.)
                    if r2 is not None:
                        pts_x2.append(y); pts_y2.append(r2)
                if pts_x:
                    ax1.errorbar(pts_x, pts_y, yerr=pts_es, marker=mk, color=col, ls='-',
                                 alpha=.8, capsize=3, label='%s die RMSE (no refit)' % arm)
                if pts_x2:
                    ax1.errorbar(pts_x2, pts_y2, marker=mk, color=col, ls='--',
                                 alpha=.8, capsize=3, label='%s die RMSE (after refit)' % arm)
            ax1.set_xlabel('empirical 1000-die stability yield')
            ax1.set_ylabel('die-mean test RMSE (normalized)')
            ax1.grid(alpha=.3)
            if ci == 0:
                ax1.set_title('%s   sigma=%g' % (ds, sigma))
        h, l = axes[0][0].get_legend_handles_labels()
        h2, l2 = axes[1][0].get_legend_handles_labels()
        fig.legend(h + h2, l + l2, loc='upper center', ncol=6, fontsize=8,
                   bbox_to_anchor=(.5, 1.0))
        fig.suptitle('%s: yield vs accuracy (arm U = uniform margin, arm Y = learnable '
                     'per-unit margin + yield certificate)' % ds, y=1.045)
        path = os.path.join(out_dir, 'pareto_%s.png' % ds)
        fig.tight_layout()
        fig.savefig(path, dpi=130, bbox_inches='tight')
        plt.close(fig)
        figs.append(path)
    return figs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--no-figures', action='store_true')
    args = ap.parse_args(argv)

    runs, cert_paths = collect_runs()
    print('[aggregate] %d run json files found' % len(runs), flush=True)
    cert_map = {}
    if cert_paths:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rec in ex.map(cert_worker, sorted(cert_paths.keys())):
                cert_map[rec['name']] = rec
                if rec.get('errors'):
                    print('[aggregate] %s: %d certificate errors (first: %s)' %
                          (rec['name'], len(rec['errors']), rec['errors'][0]), flush=True)
    groups = group(runs)
    attach_certificates(groups, cert_map)

    summary = {'generated': sorted(set(r['name'] for r in runs)),
               'kinds': discover_kinds(), 'sigmas': SIGMAS, 'deltas': DELTAS,
               'non_certified_kinds': sorted(NON_CERTIFIED),
               'datasets': {}}
    for ds in sorted(set(g['dataset'] for g in groups.values())):
        d = {'groups': [], 'mlp_reference': MLP_REFERENCE.get(ds, []),
             'best_at_yield_0.99_sigma_0.116': {}, 'pareto_front_sigma_0.116': {}}
        for key in sorted(groups.keys()):
            g = groups[key]
            if g['dataset'] != ds:
                continue
            d['groups'].append(g)
        for arm in ('U', 'Y'):
            d['best_at_yield_0.99_sigma_0.116'][arm] = best_at_yield(groups, ds, arm)
            d['pareto_front_sigma_0.116'][arm] = pareto_front(groups, ds, arm)
        # margin allocation comparison
        alloc = {}
        for arm in ('U', 'Y'):
            vals = {}
            for g in d['groups']:
                if g['arm'] != arm:
                    continue
                for k, v in (g.get('allocation') or {}).items():
                    if k == 'margin_per_unit' or not isinstance(v, dict):
                        continue
                    vals.setdefault(k, []).extend(v.get('per_seed') or [])
            alloc[arm] = {k: _ms(v) for k, v in vals.items()}
        d['margin_allocation'] = alloc
        summary['datasets'][ds] = d

    out_json = os.path.join(RUN_DIR, 'summary.json')
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2, default=float)
    print('[aggregate] wrote %s' % out_json, flush=True)
    if not args.no_figures:
        figs = make_figures(groups, RUN_DIR)
        for p in figs:
            print('[aggregate] wrote %s' % p, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
