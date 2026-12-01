#!/usr/bin/env python
"""Render runs/pareto/README.md from runs/pareto/summary.json."""
import json
import os
import sys

RUN_DIR = os.path.dirname(os.path.abspath(__file__))
SIGMAS = ['0.07', '0.116', '0.15', '0.2']
DELTAS = [0.05, 0.01, 0.001]


def f(v, n=4):
    if isinstance(v, dict):
        v = v.get('mean')
    if v is None:
        return '-'
    try:
        return ('%.' + str(n) + 'f') % float(v)
    except Exception:
        return str(v)


def fs(v, n=4):
    if not isinstance(v, dict) or v.get('mean') is None:
        return '-'
    return '%.*f +- %.*f' % (n, v['mean'], n, v.get('std') or 0.0)


def cert_table(D, sigma, arm, delta='0.01'):
    cfgs = ((D.get('certified') or {}).get(sigma, {}).get(arm, {}) or {}).get('delta_%s' % delta) or []
    strict = [c for c in cfgs if c['certified_all']]
    return cfgs, strict


def main():
    S = json.load(open(os.path.join(RUN_DIR, 'summary.json')))
    DS = S['datasets']
    out = []
    A = out.append
    A('# Yield-vs-accuracy Pareto sweep (Claim 1, Step 1B)')
    A('')
    A('Everything below is produced by `runs/pareto/aggregate.py` from the 108 finished')
    A('runs of `runs/pareto/launch.py` and is stored machine-readable in')
    A('`runs/pareto/summary.json`.  All entries are a mean +- population std over the')
    A('three seeds (0, 1, 2) unless stated otherwise.')
    A('')
    A('**Short answer: arm Y (yield-certified training with learnable per-unit margin)')
    A('is the only arm that is *certified*, but it does _not_ Pareto-dominate arm U.**')
    A('On `friedman2` and `lms_eq` arm U is strictly better at every operating point')
    A('that matters; on `lasso` the uniform-margin arm has no feasible operating point')
    A('at all (yield 0.000 everywhere) and arm Y is the only usable arm.  See section 11.')
    A('')
    A('## 1. Setup')
    A('')
    cfg = S.get('sweep_config') or {}
    A('| item | value |')
    A('|---|---|')
    A('| datasets | friedman2, lms_eq, lasso |')
    A('| hidden / threads | %s / %s |' % (cfg.get('hidden'), cfg.get('threads')))
    A('| learning rate / epochs | %s / %s |' % (cfg.get('lr'), cfg.get('epochs')))
    A('| seeds | 0, 1, 2 |')
    A('| arm U | uniform scalar margin m in {0.05, 0.1, 0.2, 0.35, 0.5, 0.75}, no yield penalty |')
    A('| arm Y | `--learn-margin --margin-min 0.01 --margin 0.1 --margin-l1 0.01 --yield-kind split --yield-sigma 0.116 --yield-delta {0.05,0.01,0.001} --yield-lambda {0.1,1.0}` |')
    A('| die evaluation | 1000 dies per sigma, sigma in {0.07, 0.116, 0.15, 0.20}, mismatch components W+leak, per-die readout refit, Newton cap 40, 2000 test samples |')
    A('| post-hoc certificate kinds | %s |' % ', '.join(S['kinds']))
    A('| certificate used for the "certified" flags | `%s` (rigorous, and tighter than `split`) |' % S['cert_kind'])
    A('')
    A('### How a certificate is read')
    A('')
    A('`cmos_mondeq/yield_bound.py` provides')
    A('')
    A('* `phi(model, sigma, delta, kind)` -> `Phi`, the certified perturbation threshold;')
    A('* `yield_margin(model, sigma, delta, kind)` -> `lambda_min(M_bar) - Phi`, the *certificate slack*.')
    A('')
    A('By Theorem 1 of `docs/icml_mondeq/theory_thm1.md` the model is **certified** at')
    A('`(sigma, delta)` iff the slack is `> 0`; the certificate then guarantees')
    A('`Pr[lambda_min(M_die) > 0] >= 1 - delta`.  All certificates in this README are')
    A('recomputed *post hoc* from the saved checkpoints (`runs/pareto/ckpt/*.pt`) with')
    A('`leak_sigma = sigma`, i.e. the W-mismatch and leak-mismatch levels are tied')
    A('together.  A configuration is called *certified* below only when **all three')
    A('seeds** have a positive slack.')
    A('')
    A('## 2. Headline numbers')
    A('')
    A('| dataset | arm | best nominal test RMSE (raw) with empirical yield >= 0.99 @ sigma=0.116 | config | split2-certified @ sigma=0.116, delta=0.01? |')
    A('|---|---|---|---|---|')
    for ds, D in DS.items():
        for arm in ('U', 'Y'):
            b = (D.get('best_at_yield') or {}).get('0.116', {}).get(arm)
            cfgs, strict = cert_table(D, '0.116', arm)
            tag = ', '.join(c['config'] for c in strict) if strict else \
                ('slack < 0 for every config' if cfgs else 'n/a')
            if not b:
                A('| %s | %s | (no config reaches yield >= 0.99) | - | %s |' % (ds, arm, tag))
            else:
                A('| %s | %s | %s | %s | %s |' % (
                    ds, arm, '%s +- %s' % (f(b['test_rmse_raw'], 4), f(b['test_rmse_raw_std'], 4)),
                    b['config'], tag))
    A('')
    A('## 3. (a) / (b) Best nominal test RMSE with empirical yield >= 0.99')
    A('')
    for sigma in ('0.116', '0.15', '0.2'):
        A('### (a/b) sigma = %s' % sigma)
        A('')
        A('| dataset | arm | config | test RMSE (raw) | test RMSE (normalized) | empirical yield |')
        A('|---|---|---|---|---|---|')
        for ds, D in DS.items():
            for arm in ('U', 'Y'):
                b = (D.get('best_at_yield') or {}).get(sigma, {}).get(arm)
                if not b:
                    A('| %s | %s | (none reaches yield >= 0.99) | - | - | - |' % (ds, arm))
                else:
                    A('| %s | %s | %s | %s +- %s | %s +- %s | %s |' % (
                        ds, arm, b['config'],
                        f(b['test_rmse_raw'], 4), f(b['test_rmse_raw_std'], 4),
                        f(b['test_rmse_normalized'], 5), f(b['test_rmse_normalized_std'], 5),
                        f(b['empirical_yield'], 3)))
        A('')
    A('## 4. (c) Smallest `split2`-certified (delta = 0.01) nominal test RMSE at sigma = 0.116')
    A('')
    A('| dataset | arm | certified configs (split2, delta=0.01) | smallest certified test RMSE (raw) | empirical yield of that config |')
    A('|---|---|---|---|---|')
    for ds, D in DS.items():
        for arm in ('U', 'Y'):
            cfgs, strict = cert_table(D, '0.116', arm)
            listing = '; '.join('%s slack %s (%d/%d seeds)' % (
                c['config'], f(c['slack_mean'], 3), c['n_certified'], c['n_seeds'])
                for c in cfgs) or '-'
            if not strict:
                A('| %s | %s | %s | (none certified) | - |' % (ds, arm, listing))
            else:
                best = min(strict, key=lambda c: c['test_rmse_raw'])
                A('| %s | %s | %s | %s +- %s | %s |' % (
                    ds, arm, ', '.join(c['config'] for c in strict),
                    f(best['test_rmse_raw'], 4), f(best['test_rmse_raw_std'], 4),
                    f(best['empirical_yield'], 3)))
    A('')
    A('### Where does arm U certify at all?')
    A('')
    A('`split2` slack (mean over seeds, delta = 0.01) for every arm-U configuration and')
    A('every sigma.  Positive = certified.')
    A('')
    A('| dataset | config | sigma=0.07 | sigma=0.116 | sigma=0.15 | sigma=0.2 |')
    A('|---|---|---|---|---|---|')
    for ds, D in DS.items():
        for g in sorted([g for g in D['groups'] if g['arm'] == 'U'], key=lambda g: g['margin']):
            cells = []
            for sigma in SIGMAS:
                rec = g['cert_slack']['split2']['%s|0.01' % sigma]
                cells.append('%+.3f%s' % (rec['mean'], '*' if rec['certified_all'] else ''))
            A('| %s | %s | %s |' % (ds, g['config'], ' | '.join(cells)))
    A('')
    A('`*` = certified for all three seeds.  No arm-U configuration is certified at any')
    A('`sigma >= 0.116` on any dataset; on `friedman2` only `m = 0.5` and `m = 0.75`')
    A('certify at `sigma = 0.07`.  Every arm-Y configuration is certified at every sigma')
    A('and every delta, with the single exception of `lms_eq d=0.001 lambda=0.1`,')
    A('which certifies for 2 of 3 seeds.')
    A('')
    A('## 5. (d) Does arm Y Pareto-dominate arm U?')
    A('')
    A('A configuration `a` dominates `b` when it has a **higher** empirical yield and a')
    A('**lower** nominal test RMSE (raw) than `b`.')
    A('')
    for sigma in SIGMAS:
        A('### sigma = %s' % sigma)
        A('')
        A('| dataset | arm | config | empirical yield | test RMSE (raw) | dominated by the other arm? |')
        A('|---|---|---|---|---|---|')
        for ds, D in DS.items():
            dom = (D.get('dominance') or {}).get(sigma, {})
            for row in dom.get('rows', []):
                if row['arm'] == 'U':
                    flag = ('yes, by %s' % ', '.join(row.get('dominating_Y') or [])) \
                        if row.get('dominated_by_Y') else 'no'
                else:
                    flag = ('yes, by %s' % ', '.join(row.get('dominating_U') or [])) \
                        if row.get('dominated_by_U') else 'no'
                A('| %s | %s | %s | %s | %s | %s |' % (
                    ds, row['arm'], row['config'], f(row['yield'], 3),
                    f(row['test_rmse_raw'], 4), flag))
        A('')
        A('Pareto front over **both** arms (higher yield, lower RMSE):')
        A('')
        A('| dataset | arm | config | empirical yield | test RMSE (raw) |')
        A('|---|---|---|---|---|')
        for ds, D in DS.items():
            for p in (D.get('dominance') or {}).get(sigma, {}).get('front', []):
                A('| %s | %s | %s | %s | %s |' % (ds, p['arm'], p['config'],
                                                  f(p['yield'], 3), f(p['test_rmse_raw'], 4)))
        A('')
    A('## 6. (e) How does arm Y allocate the margin?')
    A('')
    A('Per-unit quantities are pooled over the 18 runs of each arm (6 configs x 3')
    A('seeds); correlations are averaged **within** a run (the margin is constant')
    A('inside an arm-U run, so arm-U correlations are undefined by construction).')
    A('')
    A('| quantity | ' + ' | '.join(DS.keys()) + ' |')
    A('|---|' + '---|' * len(DS))
    sel_rows = [
        ('arm U: swept margins (m_i constant inside a run)',
         lambda D: '{0.05, 0.1, 0.2, 0.35, 0.5, 0.75}'),
        ('arm Y: min m_i / mean m_i / max m_i',
         lambda D: '%s / %s / %s' % (
             f(D['selectivity']['Y'].get('margin_min'), 4),
             f(D['selectivity']['Y'].get('margin_mean'), 4),
             f(D['selectivity']['Y'].get('margin_max'), 4))),
        ('arm Y: CV of m_i (within run)',
         lambda D: fs((D.get('margin_allocation') or {}).get('Y', {}).get('margin_cv'), 3)),
        ('arm Y: m_i / mean(m) spread (min .. max)',
         lambda D: '%.2f .. %.2f' % (D['selectivity']['Y'].get('margin_rel_min', 0),
                                     D['selectivity']['Y'].get('margin_rel_max', 0))),
        ('arm Y: gamma min / mean / max',
         lambda D: '%s / %s / %s' % (
             f((D.get('margin_allocation') or {}).get('Y', {}).get('gamma_min'), 3),
             f((D.get('margin_allocation') or {}).get('Y', {}).get('gamma_mean'), 3),
             f((D.get('margin_allocation') or {}).get('Y', {}).get('gamma_max'), 3))),
        ('arm U: gamma min / mean / max',
         lambda D: '%s / %s / %s' % (
             f((D.get('margin_allocation') or {}).get('U', {}).get('gamma_min'), 3),
             f((D.get('margin_allocation') or {}).get('U', {}).get('gamma_mean'), 3),
             f((D.get('margin_allocation') or {}).get('U', {}).get('gamma_max'), 3))),
        ('arm Y: abs(W_ii) mean / max',
         lambda D: '%s / %s' % (
             f(D['selectivity']['Y'].get('wii_abs_mean'), 3),
             f(D['selectivity']['Y'].get('wii_abs_max'), 3))),
        ('arm U: abs(W_ii) mean / max',
         lambda D: '%s / %s' % (
             f(D['selectivity']['U'].get('wii_abs_mean'), 3),
             f(D['selectivity']['U'].get('wii_abs_max'), 3))),
        ('arm Y: lambda_min(nominal operator)',
         lambda D: fs((D.get('margin_allocation') or {}).get('Y', {}).get('lam_min_nominal'), 3)),
        ('arm U: lambda_min(nominal operator)',
         lambda D: fs((D.get('margin_allocation') or {}).get('U', {}).get('lam_min_nominal'), 3)),
        ('arm Y: lambda_min(a^T a)',
         lambda D: fs((D.get('margin_allocation') or {}).get('Y', {}).get('lam_min_ataa'), 3)),
        ('arm U: lambda_min(a^T a)',
         lambda D: fs((D.get('margin_allocation') or {}).get('U', {}).get('lam_min_ataa'), 3)),
        ('arm Y: corr(m_i, r_i) Pearson / Spearman (within run)',
         lambda D: '%s / %s' % (
             f(D['selectivity']['Y'].get('corr_m_r_per_run_mean'), 3),
             f(D['selectivity']['Y'].get('spearman_m_r_per_run_mean'), 3))),
        ('arm Y: corr(m_i, gamma_i) (within run)',
         lambda D: f(D['selectivity']['Y'].get('corr_m_gamma_per_run_mean'), 3)),
        ('arm Y: corr(m_i, abs(W_ii)) (within run)',
         lambda D: f(D['selectivity']['Y'].get('corr_m_abswii_per_run_mean'), 3)),
        ('arm Y: corr(m_i, (a^T a)_ii) (within run)',
         lambda D: f(D['selectivity']['Y'].get('corr_m_ataa_per_run_mean'), 3)),
        ('arm Y: units with m_i >= r_i (rigorous per-unit requirement)',
         lambda D: '%.1f %%' % (100 * D['selectivity']['Y'].get('frac_units_m_ge_r', 0))),
        ('arm Y: median m_i / r_i',
         lambda D: f(D['selectivity']['Y'].get('median_m_over_r'), 2)),
    ]
    for label, fn in sel_rows:
        A('| %s | %s |' % (label, ' | '.join(fn(D) for D in DS.values())))
    A('')
    A('`r_i = z * sigma * sqrt(gamma_i^2 + (s_max W_ii)^2)` with `z = Phi^{-1}(1-delta/n) = 3.42`')
    A('(`delta = 0.01`, `n = 32`, `sigma = 0.116`) is the diagonal-only Gaussian requirement of')
    A('Theorem 1, i.e. the same expression the repo\'s differentiable surrogate uses.')
    A('')
    A('## 7. (f) Yield phase transition (arm U)')
    A('')
    A('* `empirical crossing` = the margin at which the seed-mean 1000-die yield of arm U')
    A('  crosses the level (linear interpolation over the swept margins).')
    A('* `split2 m*` = the margin at which the post-hoc `split2` certificate slack')
    A('  `lambda_min(M_bar) - Phi_split2` (`delta = 0.01`) becomes zero, with the margin')
    A('  treated as a free parameter of the *trained* arm-U weights (root search over')
    A('  m in %s, mean +- std over the 18 arm-U checkpoints).' % S.get('margin_grid'))
    A('* `diag-Gauss m*` = the diagonal-only Gaussian prediction')
    A('  `m* ~ z * sigma * max_i sqrt(gamma_i^2 + (s_max W_ii)^2)` with the union-bound')
    A('  quantile `z = Phi^{-1}(1 - delta/n)`, solved by a fixed point because `W_ii`')
    A('  itself depends on the margin.')
    A('')
    for ds, D in DS.items():
        A('### %s' % ds)
        A('')
        A('| sigma | yield=0.5 crossing | yield=0.9 crossing | yield=0.99 crossing | split2 m* (delta=0.01) | diag-Gauss m* | split2 / 0.99-crossing | diag-Gauss / 0.99-crossing |')
        A('|---|---|---|---|---|---|---|---|')
        for sigma in SIGMAS:
            ph = (D.get('phase') or {}).get(sigma, {})
            c99 = ph.get('empirical_cross_0.99')
            s2 = ph.get('split2_m_star', {})
            dg = ph.get('diag_gauss_m_star', {})

            def cross(v):
                if v is None:
                    return 'no crossing (m <= 0.75)'
                try:
                    return '%.3f' % float(v)
                except Exception:
                    return str(v)

            def ratio(v):
                try:
                    return '%.2fx' % (float(v) / float(c99))
                except Exception:
                    return '-'
            A('| %s | %s | %s | %s | %s | %s | %s | %s |' % (
                sigma, cross(ph.get('empirical_cross_0.5')), cross(ph.get('empirical_cross_0.9')),
                cross(c99), fs(s2, 3), fs(dg, 3), ratio(s2.get('mean')), ratio(dg.get('mean'))))
        A('')
        A('Arm-U empirical yield vs margin (seed mean):')
        A('')
        A('| margin | ' + ' | '.join('yield@%s' % s for s in SIGMAS) + ' |')
        A('|---|' + '---|' * len(SIGMAS))
        for g in sorted([g for g in D['groups'] if g['arm'] == 'U'], key=lambda g: g['margin']):
            A('| %g | %s |' % (g['margin'], ' | '.join(
                f(g['per_sigma'][s]['empirical_yield']['mean'], 3) for s in SIGMAS)))
        A('')
    A('## 8. Die-level accuracy (before / after the per-die readout refit)')
    A('')
    A('Die-mean test RMSE (raw) over the 50 dies that are evaluated with an RMSE, at')
    A('sigma = 0.116.  The refit re-fits the readout on 512 calibration samples of the')
    A('same die; the columns are seed means.')
    A('')
    A('| dataset | arm | config | nominal test RMSE | die RMSE (no refit) | die RMSE (after refit) |')
    A('|---|---|---|---|---|---|')
    for ds, D in DS.items():
        for g in sorted(D['groups'], key=lambda g: (g['arm'], g['margin'] or 0,
                                                    g['yield_delta'] or 0, g['yield_lambda'] or 0)):
            ps = g['per_sigma']['0.116']
            A('| %s | %s | %s | %s | %s | %s |' % (
                ds, g['arm'], g['config'], f(g['test_rmse_raw']['mean'], 4),
                f(ps['rmse_raw_all_mean']['mean'], 3),
                f(ps['refit_rmse_raw_all_mean']['mean'], 3)))
    A('')
    A('## 9. Full per-dataset tables')
    A('')
    for ds, D in DS.items():
        A('### %s - arm U (uniform scalar margin)' % ds)
        A('')
        A('| margin | test RMSE (norm) | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) |')
        A('|---|---|---|---|---|---|---|---|---|')
        for g in sorted([g for g in D['groups'] if g['arm'] == 'U'], key=lambda g: g['margin']):
            ps = g['per_sigma']
            cs = g['cert_slack']['split2']
            cm = '/'.join(f(cs['0.116|%g' % d]['mean'], 3) for d in DELTAS)
            A('| %g | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                g['margin'], fs(g['test_rmse_normalized'], 5), fs(g['test_rmse_raw'], 4),
                f(ps['0.07']['empirical_yield']['mean'], 3),
                f(ps['0.116']['empirical_yield']['mean'], 3),
                f(ps['0.15']['empirical_yield']['mean'], 3),
                f(ps['0.2']['empirical_yield']['mean'], 3),
                cm, f(g['phi']['split2']['0.116|0.01']['mean'], 3)))
        A('')
        A('### %s - arm Y (learnable per-unit margin + yield certificate)' % ds)
        A('')
        A('| delta | lambda | test RMSE (norm) | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | m_i min/mean/max |')
        A('|---|---|---|---|---|---|---|---|---|---|---|')
        for g in sorted([g for g in D['groups'] if g['arm'] == 'Y'],
                        key=lambda g: (g['yield_delta'] or 0, g['yield_lambda'] or 0)):
            ps = g['per_sigma']
            cs = g['cert_slack']['split2']
            cm = '/'.join(f(cs['0.116|%g' % d]['mean'], 3) for d in DELTAS)
            al = g.get('allocation') or {}
            A('| %g | %g | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s / %s |' % (
                g['yield_delta'], g['yield_lambda'], fs(g['test_rmse_normalized'], 5),
                fs(g['test_rmse_raw'], 4),
                f(ps['0.07']['empirical_yield']['mean'], 3),
                f(ps['0.116']['empirical_yield']['mean'], 3),
                f(ps['0.15']['empirical_yield']['mean'], 3),
                f(ps['0.2']['empirical_yield']['mean'], 3),
                cm, f(g['phi']['split2']['0.116|0.01']['mean'], 3),
                f(al.get('margin_min'), 3), f(al.get('margin_mean'), 3), f(al.get('margin_max'), 3)))
        A('')
    A('## 10. Figures')
    A('')
    for ds in DS:
        A('![%s](pareto_%s.png)' % (ds, ds))
        A('')
        A('![%s refit](pareto_refit_%s.png)' % (ds, ds))
        A('')
    A('## 11. Interpretation')
    A('')
    A('### 11.1 What arm Y buys, and what it costs')
    A('')
    A('Arm Y is the only arm that produces a **rigorous certificate**: with')
    A('`split2` at `delta = 0.01` every arm-Y configuration is certified at every')
    A('`sigma in {0.07, 0.116, 0.15, 0.2}` on all three datasets (one exception:')
    A('`lms_eq d=0.001 lambda=0.1` certifies for 2 of 3 seeds), and the empirical')
    A('1000-die yield is 1.000 everywhere.  The price is a **2.9-4.9x larger nominal')
    A('test RMSE**:')
    A('')
    A('| dataset | best arm-U config @ yield>=0.99, sigma=0.116 | RMSE (raw) | best arm-Y config | RMSE (raw) | arm-Y penalty |')
    A('|---|---|---|---|---|---|')
    for ds, D in DS.items():
        bu = (D.get('best_at_yield') or {}).get('0.116', {}).get('U')
        by = (D.get('best_at_yield') or {}).get('0.116', {}).get('Y')
        if bu and by:
            A('| %s | %s | %s | %s | %s | %.1fx |' % (
                ds, bu['config'], f(bu['test_rmse_raw'], 4), by['config'],
                f(by['test_rmse_raw'], 4), by['test_rmse_raw'] / bu['test_rmse_raw']))
        else:
            A('| %s | %s | %s | %s | %s | - |' % (
                ds, bu['config'] if bu else '(no feasible config)', f(bu['test_rmse_raw'], 4) if bu else '-',
                by['config'] if by else '-', f(by['test_rmse_raw'], 4) if by else '-'))
    A('')
    A('### 11.2 Does arm Y Pareto-dominate arm U?  No.')
    A('')
    A('* **friedman2, sigma = 0.116**: arm U *dominates* arm Y - every arm-Y')
    A('  configuration is dominated by arm U at `m = 0.2, 0.35, 0.5, 0.75`')
    A('  (yield 1.000 vs 1.000, RMSE 1.75-3.15 vs 8.49-13.48).  The Pareto front')
    A('  consists of arm-U points only.')
    A('* **lms_eq, sigma = 0.116**: same picture - arm U dominates every arm-Y')
    A('  configuration (`m = 0.35, 0.5, 0.75`; RMSE 0.053-0.080 vs 0.141-0.173).')
    A('  At `sigma = 0.2` the picture is mixed: `m = 0.35` and `m = 0.5` reach')
    A('  yield 0.996 at RMSE 0.053-0.060, which dominates 1 of the 6 arm-Y points')
    A('  (`d=0.001 lambda=0.1`, yield 0.940); the two best arm-Y points')
    A('  (`d=0.05 lambda=0.1` and `d=0.01 lambda=0.1`) are strictly better in yield')
    A('  (1.000 vs 0.996) but 2.3-2.6x worse in RMSE, so they stay on the front.')
    A('* **lasso**: *neither* arm dominates.  Arm U has yield 0.000 at every swept')
    A('  margin and every sigma (its trained crossbar is enormous: mean |W_ii| = 3.55,')
    A('  max 10.1, so the mismatch destroys stability), while arm Y reaches yield')
    A('  1.000 at RMSE 0.124 vs 0.043.  The two arms sit on opposite ends of the')
    A('  front: arm U at (yield 0, RMSE 0.043), arm Y at (yield 1.000, RMSE 0.124).')
    A('  A uniform margin in {0.05 ... 0.75} simply cannot buy stability here, so')
    A('  arm Y is the only usable arm - but it does not dominate arm U in the')
    A('  Pareto sense because its RMSE is 2.9x larger.')
    A('')
    A('So the correct statement is: **arm Y does not Pareto-dominate arm U anywhere.**')
    A('It dominates in the *yield* dimension exactly where the uniform-margin arm has')
    A('no feasible operating point (lasso, and the `sigma = 0.2` tail of lms_eq), and it')
    A('is dominated everywhere else.  What arm Y uniquely provides is the')
    A('**certificate**; what arm U uniquely provides is **accuracy**.')
    A('')
    A('### 11.3 Why is arm Y so much less accurate?  The margin is not the mechanism.')
    A('')
    A('The post-hoc operator statistics show that arm Y does **not** buy its stability')
    A('with the construction margin.  The nominal certified operator is')
    A('`diag(m) + a^T a` (up to the skew part), so `lambda_min(nominal)` is essentially')
    A('the margin itself for arm U, while for arm Y:')
    A('')
    A('| dataset | arm | lambda_min(nominal) | lambda_min(a^T a) | mean margin | mean abs(W_ii) | mean gamma |')
    A('|---|---|---|---|---|---|---|')
    for ds, D in DS.items():
        for arm in ('U', 'Y'):
            al = (D.get('margin_allocation') or {}).get(arm, {})
            sel = D['selectivity'][arm]
            A('| %s | %s | %s | %s | %s | %s | %s |' % (
                ds, arm, f(al.get('lam_min_nominal'), 3), f(al.get('lam_min_ataa'), 3),
                f(sel.get('margin_mean'), 3), f(sel.get('wii_abs_mean'), 3),
                f(sel.get('gamma_mean'), 3)))
    A('')
    A('* Arm U: `lambda_min(nominal) = m` exactly (`lambda_min(a^T a) ~ 1e-10`, the')
    A('  feedback matrix is numerically singular), so the swept margin *is* the')
    A('  stability budget.')
    A('* Arm Y: `lambda_min(nominal) = 1.07-1.27` while the learned margins are only')
    A('  `m_i ~ 0.14-0.16`; the extra slack comes from `lambda_min(a^T a) = 0.82-1.03`,')
    A('  i.e. from a learned feedback matrix with a large positive-definite part.')
    A('  At the same time the crossbar shrinks (mean |W_ii| 0.94/0.84/0.67 for arm Y')
    A('  vs 0.25/3.55/0.29 for arm U on friedman2/lasso/lms_eq) and the leak is reduced')
    A('  (mean gamma 0.33/0.40/0.43 vs 0.45/0.30/0.48).  Both changes are exactly')
    A('  what the yield penalty asks for - and both cost accuracy, which is where the')
    A('  2.9-4.9x RMSE penalty comes from.')
    A('* Consequence: for arm U, *increasing* the margin does not monotonically help.')
    A('  On lasso the `split2` slack gets **worse** with a larger margin')
    A('  (-3.16 at m=0.05 -> -8.64 at m=0.75) because the trained crossbar grows with')
    A('  the margin, and on `lms_eq` the slack is best at `m = 0.35` (-0.537) and')
    A('  degrades again at `m = 0.75` (-1.073).  A uniform margin is therefore *not*')
    A('  a cheap substitute for yield-certified training.')
    A('')
    A('### 11.4 Is the arm-Y margin allocation selective?  Weakly.')
    A('')
    A('The learned margins are genuinely heterogeneous (CV 0.09-0.26;')
    A('`m_i / mean(m)` spans 0.45-4.13), but the allocation only *weakly* follows the')
    A('mismatch drivers:')
    A('')
    A('* within a run, `corr(m_i, r_i)` with the diagonal-only requirement')
    A('  `r_i = z sigma sqrt(gamma_i^2 + (s_max W_ii)^2)` is 0.57 / 0.23 / 0.16')
    A('  (Pearson) and 0.48 / 0.19 / 0.11 (Spearman) on friedman2 / lms_eq / lasso.')
    A('  The direction is right but the effect is weak.')
    A('* `corr(m_i, gamma_i)` is **negative** (-0.55 / -0.29 / -0.16): arm Y gives')
    A('  *more* margin to the units with the *smaller* leak, not to the leak-heavy')
    A('  ones.  The reason is structural.  Writing `c_i = gamma_i - s_max W_ii` for the')
    A('  diagonal entry of the nominal operator, the model algebra gives')
    A('  `(a^T a)_ii = c_i - m_i` (verified to 3e-7 on every checkpoint).  Inside an')
    A('  arm-Y model `c_i` is essentially *constant* over the 32 units (relative')
    A('  spread 0.4 % / 2.2 % / 8.2 % on friedman2 / lasso / lms_eq, versus 37 % /')
    A('  58 % / 60 % for arm U): arm Y **equalises the diagonal budget** across units')
    A('  and then splits it between the construction margin and the learned')
    A('  self-feedback, `(a^T a)_ii = c - m_i` (e.g. `c = 1.138` for')
    A('  `friedman2 d=0.01 lambda=0.1`).  Hence')
    A('  `corr(m_i, (a^T a)_ii) = -0.99 / -0.94 / -0.63` and')
    A('  `|W_ii| = c - gamma_i` (anti-correlated with the leak).  The margin is a')
    A('  *complement of the learned self-feedback*, not a protective allocation on')
    A('  fragile units.')
    A('* the learned margins do **not** meet the rigorous per-unit diagonal')
    A('  requirement: `m_i >= r_i` holds for 0.7 % / 1.4 % / 0.0 % of the units and')
    A('  the median `m_i / r_i` is 0.41 / 0.50 / 0.36.  The certificate is obtained')
    A('  through the *global* spectral structure (`lambda_min(a^T a) ~ 0.8-1.0`), not')
    A('  through the per-unit margins.')
    A('')
    A('Honest summary: the per-unit margin is a real but *secondary* knob in Algorithm 1;')
    A('the dominant effect of the yield-certified objective is the wholesale')
    A('re-scaling of the crossbar (smaller |W_ii|, smaller leak, a large positive')
    A('`a^T a` part).  A claim that "the learned margin is selectively allocated to the')
    A('mismatch-fragile units" is **not** supported by this sweep.')
    A('')
    A('### 11.5 The yield phase transition and how good the predictions are')
    A('')
    A('For arm U the empirical yield is a sharp function of the margin (friedman2,')
    A('`sigma = 0.116`: 0.000 at m=0.05, 0.289 at m=0.1, 1.000 at m=0.2).  The')
    A('yield=0.5 crossing is at m = 0.072 / 0.130 / 0.149 / 0.171 for')
    A('`sigma = 0.07 / 0.116 / 0.15 / 0.2` (friedman2) and 0.073 / 0.137 / 0.152 /')
    A('0.231 (lms_eq).')
    A('')
    A('* The **diagonal-only Gaussian approximation**')
    A('  `m* ~ z sigma max_i sqrt(gamma_i^2 + (s_max W_ii)^2)` predicts the')
    A('  transition surprisingly well: 0.147 / 0.228 / 0.285 / 0.367 (friedman2)')
    A('  against empirical yield=0.99 crossings of 0.155 / 0.199 / 0.250 / 0.345 -')
    A('  i.e. within 5-15 %.  It is a good *predictive* model, but it is not a')
    A('  certificate.')
    A('* The **rigorous `split2` certificate** needs `m* = 0.362 / 0.625 / 0.786 /')
    A('  1.004` (friedman2), i.e. 2.3-3.1x the empirical yield=0.99 crossing and')
    A('  4.8-5.9x the yield=0.5 crossing: it is a valid but clearly conservative guarantee')
    A('  (it also pays for the off-diagonal part and for the worst case over the 32')
    A('  diagonal coordinates).  On `lms_eq` at `sigma = 0.2` the required margin')
    A('  exceeds the search range (m* > 1.25).')
    A('* On **lasso** there is no transition inside the swept range: the empirical')
    A('  yield is 0.000 at every margin, and both predictions agree - the')
    A('  diagonal-Gaussian requirement is 1.9-13.1 and the `split2` root is above')
    A('  1.25, far outside the swept range {0.05 ... 0.75}.')
    A('')
    A('### 11.6 Die-level behaviour')
    A('')
    A('Without a per-die readout refit the die-mean test RMSE is up to 27x the')
    A('nominal RMSE (friedman2 arm U `m=0.2`: 47.97 vs 1.75; typically 3-10x).  The')
    A('ridge refit on 512 calibration samples of the same die recovers most of it')
    A('(3.26 for that run), and the residual gap tracks the nominal RMSE of each arm.')
    A('For lasso arm U the die RMSE stays ~6-7x the nominal value (0.29-0.31 vs')
    A('0.043-0.052) because the dies are unstable and the Newton solver does not')
    A('converge, whereas arm Y keeps its die RMSE at the nominal level')
    A('(0.128-0.138 vs 0.124-0.136).')
    A('')
    A('### 11.7 Threats to validity / what this sweep does not show')
    A('')
    A('* One training run per (dataset, arm, config, seed) with a single learning')
    A('  rate (3e-3) and 70 epochs; the accuracy differences between the arms are')
    A('  large (2.9-4.9x) so they are not seed noise, but the *optimal* uniform margin')
    A('  for lasso was never in the swept range, so arm U may look worse than it is.')
    A('* The certificate is evaluated on the *same* checkpoint that produced the')
    A('  empirical yield (in-sample for the certificate, out-of-sample only over the')
    A('  1000 Monte-Carlo dies).')
    A('* The mismatch model is the same log-normal one the certificate is proved')
    A('  for (W and leak inflated by `exp(sigma Z)`, `sigma` tied for W and leak);')
    A('  `sigma = 0.2` is outside the calibrated range of the mismatch model used')
    A('  elsewhere in the repo.')
    A('* Only `split2`, `split`, `gaussian_taylor` and `worstcase_spectral` were')
    A('  re-evaluated post hoc; `bernstein`, `worstcase_frobenius`, `proxy` and `bvh`')
    A('  are available in `cmos_mondeq/yield_bound.py` but were not needed here')
    A('  (`proxy` and `bvh` are not certificates).')
    A('* `split2` is uniformly the tightest of the four rigorous bounds measured')
    A('  here (e.g. friedman2 arm Y `d=0.01 lambda=0.1` at sigma=0.116, delta=0.01:')
    A('  `Phi_split2 = 0.333`, `Phi_split = 0.337`, `Phi_gaussian_taylor = 0.946`,')
    A('  `Phi_worstcase_spectral = 1.210`).')
    A('')
    open(os.path.join(RUN_DIR, 'README.md'), 'w').write('\n'.join(out) + '\n')
    print('wrote README.md (%d lines)' % len(out))


if __name__ == '__main__':
    sys.exit(main())
