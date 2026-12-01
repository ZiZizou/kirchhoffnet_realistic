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


def arms_of(D):
    """Arms present in a dataset block (round-1 arms first)."""
    have = set(g['arm'] for g in D.get('groups', []))
    return [a for a in ('U', 'Y', 'Y2a', 'Y2b', 'Y2c', 'Y2d') if a in have]


def round2_section(S, DS):
    """The 'Round 2' section: the answers to the round-2 questions."""
    out = []
    A = out.append
    A('## 12. Round 2: closing arm Y\'s accuracy gap')
    A('')
    A('Round 1 left one clear problem: the yield-certified arm Y is the only arm')
    A('that is *certified*, but it pays a 2.9-4.9x nominal-RMSE penalty.  Round 2')
    A('asks whether that penalty can be removed.  Four new arms were trained')
    A('(93 runs: 81 of the specified round-2 grid + 12 of the diagnostic arm Y2d,')
    A('`runs/pareto/launch_r2.py`, outputs `runs/pareto/R2_*.json`):')
    A('')
    A('| arm | what it is | training objective | epochs |')
    A('|---|---|---|---|')
    A('| Y2a | **fine-tune** of the arm-U checkpoint (uniform margin `m = 0.2`, the')
    A('  accurate model) with a learnable per-unit margin initialised at the same')
    A('  `m = 0.2` | rigorous `split2` certificate, `delta = 0.01`, `sigma = 0.116`,')
    A('  `lambda in {0.01, 0.1}`, **5-epoch warm-up** of the yield weight, no')
    A('  margin-L1 cost | 30 |')
    A('| Y2b | same fine-tune | **non-rigorous** calibrated `gauss_proxy` predictor,')
    A('  `delta in {0.01, 0.001}`, `lambda in {0.1, 1.0}`, 5-epoch warm-up | 30 |')
    A('| Y2c | **from scratch** (control for "the fine-tune start is what helps") |')
    A('  rigorous `split2`, `delta = 0.01`, `lambda = 0.01`, `margin = 0.2` | 70 |')
    A('| Y2d | *diagnostic arm added beyond the specified grid*: Y2a with a')
    A('  **fine-tuning** learning rate (`lr = 3e-4`) and 70 epochs, to separate the')
    A('  effect of the learning rate from the effect of the objective |')
    A('  rigorous `split2`, `delta = 0.01`, `lambda = 0.1`, 5-epoch warm-up | 70 |')
    A('')
    A('Everything else is identical to round 1: hidden 32, lr 3e-3 (except the')
    A('diagnostic arm Y2d, which uses lr 3e-4), batch 256,')
    A('`ift-dense`, 1000 dies per sigma, sigma in {0.07, 0.116, 0.15, 0.20}, mismatch')
    A('components W+leak, per-die readout refit, Newton cap 40, 2000 test samples.')
    A('On `lasso` the fine-tunes are run from **two** arm-U checkpoints (`m = 0.2`')
    A('and `m = 0.05`) because the uniform-margin arm has yield 0 at every margin')
    A('there; the arm-U checkpoints are the *same* weights that produced the round-1')
    A('numbers, so the fine-tunes start from the accurate operating point.  (Note')
    A('that the *best nominal* arm-U lasso checkpoint is actually `m = 0.1`')
    A('(RMSE 0.0428) rather than `m = 0.05` (0.0521); the `m = 0.05` start was the')
    A('one prescribed for round 2, and `m = 0.1` was not swept.)')
    A('')
    A('### 12.1 (a)/(b) Best nominal test RMSE with empirical yield >= 0.99')
    A('')
    for sigma in ('0.116', '0.15', '0.2'):
        A('#### sigma = %s' % sigma)
        A('')
        A('| dataset | arm | config | test RMSE (raw) | test RMSE (norm) | empirical yield |')
        A('|---|---|---|---|---|---|')
        for ds, D in DS.items():
            for arm in arms_of(D):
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
    A('### 12.2 (c) Best `split2`-certified (delta = 0.01) nominal test RMSE')
    A('')
    A('The certificate is the *rigorous* `split2` slack recomputed post hoc from the')
    A('saved checkpoint, i.e. the same quantity that certifies arm Y in round 1.')
    A('A configuration counts as certified only when **all three seeds** have a')
    A('positive slack.')
    A('')
    for sigma in ('0.07', '0.116'):
        A('#### sigma = %s' % sigma)
        A('')
        A('| dataset | arm | certified configs (split2, delta=0.01) | smallest certified test RMSE (raw) | empirical yield of that config |')
        A('|---|---|---|---|---|')
        for ds, D in DS.items():
            for arm in arms_of(D):
                cfgs, strict = cert_table(D, sigma, arm)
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
    A('### 12.3 (d) Does any round-2 arm Pareto-dominate arm U?')
    A('')
    A('`a` dominates `b` when it has a **higher** empirical yield and a **lower**')
    A('nominal test RMSE (raw).  "dominates all of U" means that *every* arm-U')
    A('configuration of that dataset is dominated by at least one configuration of')
    A('the round-2 arm.')
    A('')
    A('| dataset | sigma | round-2 arm | dominates all of arm U? | dominates some of arm U? | dominated by arm U? | best RMSE of the arm |')
    A('|---|---|---|---|---|---|---|')
    for ds, D in DS.items():
        for sigma in SIGMAS:
            da = (D.get('dominance_all') or {}).get(sigma, {})
            pair = da.get('pair') or {}
            rows = da.get('rows') or []
            for arm in arms_of(D):
                if arm in ('U', 'Y'):
                    continue
                pu = pair.get('%s>U' % arm) or {}
                puY = pair.get('U>%s' % arm) or {}
                best = min([r['test_rmse_raw'] for r in rows if r['arm'] == arm] or [None])
                A('| %s | %s | %s | %s | %s | %s | %s |' % (
                    ds, sigma, arm,
                    'yes' if pu.get('a_dominates_b_all') else 'no',
                    'yes (%d/%d)' % (pu.get('n_b_dominated', 0), pu.get('n_b', 0))
                    if pu.get('a_dominates_b_any') else 'no',
                    'yes' if puY.get('a_dominates_b_all') else
                    ('partly' if puY.get('a_dominates_b_any') else 'no'),
                    f(best, 4)))
    A('')
    A('*On `lasso` the "dominates some of arm U" entries are degenerate: every')
    A('arm-U lasso configuration has yield 0.000, so a round-2 configuration with')
    A('a slightly lower RMSE at the same (zero) yield mechanically dominates it.')
    A('No round-2 arm reaches a positive yield on lasso, so this is not a real')
    A('Pareto improvement - it is the zero-yield tie of section 11.2.*')
    A('')
    A('Pareto front over **all** arms (higher yield, lower RMSE), sigma = 0.116:')
    A('')
    A('| dataset | arm | config | empirical yield | test RMSE (raw) |')
    A('|---|---|---|---|---|')
    for ds, D in DS.items():
        for p in ((D.get('dominance_all') or {}).get('0.116', {}) or {}).get('front', []):
            A('| %s | %s | %s | %s | %s |' % (ds, p['arm'], p['config'],
                                              f(p['yield'], 3), f(p['test_rmse_raw'], 4)))
    A('')
    A('### 12.4 (e) How do the round-2 arms allocate the margin?')
    A('')
    A('Per-unit quantities pooled over the runs of each arm; the correlations are')
    A('averaged **within** a run.')
    A('')
    A('| quantity | ' + ' | '.join(DS.keys()) + ' |')
    A('|---|' + '---|' * len(DS))
    rows = []
    for arm in ('U', 'Y', 'Y2a', 'Y2b', 'Y2c', 'Y2d'):
        rows.append(('arm %s: min m_i / mean m_i / max m_i' % arm,
                     lambda D, arm=arm: '%s / %s / %s' % (
                         f(D['selectivity'].get(arm, {}).get('margin_min'), 4),
                         f(D['selectivity'].get(arm, {}).get('margin_mean'), 4),
                         f(D['selectivity'].get(arm, {}).get('margin_max'), 4))))
        rows.append(('arm %s: CV of m_i (within run)' % arm,
                     lambda D, arm=arm: fs((D.get('margin_allocation') or {}).get(arm, {})
                                           .get('margin_cv'), 3)))
        rows.append(('arm %s: lambda_min(nominal operator)' % arm,
                     lambda D, arm=arm: fs((D.get('margin_allocation') or {}).get(arm, {})
                                           .get('lam_min_nominal'), 3)))
        rows.append(('arm %s: lambda_min(a^T a)' % arm,
                     lambda D, arm=arm: fs((D.get('margin_allocation') or {}).get(arm, {})
                                           .get('lam_min_ataa'), 3)))
        rows.append(('arm %s: mean abs(W_ii) / mean gamma' % arm,
                     lambda D, arm=arm: '%s / %s' % (
                         f(D['selectivity'].get(arm, {}).get('wii_abs_mean'), 3),
                         f(D['selectivity'].get(arm, {}).get('gamma_mean'), 3))))
        rows.append(('arm %s: corr(m_i, r_i) Pearson (within run)' % arm,
                     lambda D, arm=arm: f(D['selectivity'].get(arm, {}).get('corr_m_r_per_run_mean'), 3)))
        rows.append(('arm %s: units with m_i >= r_i' % arm,
                     lambda D, arm=arm: '%.1f %%' % (
                         100 * D['selectivity'].get(arm, {}).get('frac_units_m_ge_r', 0))))
    for label, fn in rows:
        A('| %s | %s |' % (label, ' | '.join(fn(D) for D in DS.values())))
    A('')
    A('`r_i = z * sigma * sqrt(gamma_i^2 + (s_max W_ii)^2)` with')
    A('`z = Phi^{-1}(1-delta/n) = 3.42` (`delta = 0.01`, `n = 32`, `sigma = 0.116`).')
    A('')
    A('### 12.5 The `gauss_proxy` predictor (non-rigorous) and its calibration')
    A('')
    A('`gauss_proxy` is **not** a certificate.  It predicts the eigenvalue deficit')
    A('`lambda_min(M_nominal) - lambda_min(M_die)` with')
    A('`Phi = z * max_i sqrt(sigma_l^2 gamma_i^2 + sigma^2 (s_max W_ii)^2) + 2 nu_off`')
    A('(`z = Phi_N^{-1}(1 - delta/(2n))`, `nu_off` the semicircle edge of the')
    A('off-diagonal perturbation).  Two things are checked here: how close the')
    A('predicted `Phi` is to the *empirical* `1-delta` quantile of the deficit, and')
    A('how the proxy slack compares with the rigorous `split2` slack.')
    A('')
    A('| dataset | arm | config | Phi_gauss_proxy | empirical q_{0.99} deficit | Phi / q | split2 slack@0.116 (d=0.01) | gauss_proxy slack@0.116 (d=0.01) |')
    A('|---|---|---|---|---|---|---|---|')
    for ds, D in DS.items():
        for g in sorted([g for g in D['groups'] if g['arm'] != 'U'],
                        key=lambda g: (g['arm'], g.get('init_tag') or '',
                                        g['yield_delta'] or 0, g['yield_lambda'] or 0)):
            cal = g.get('proxy_calib') or {}
            s2 = (g['cert_slack']['split2']['0.116|0.01']['mean'])
            gp = (g['cert_slack'].get('gauss_proxy', {}) or {}).get('0.116|0.01', {}).get('mean')
            A('| %s | %s | %s | %s | %s | %s | %s | %s |' % (
                ds, g['arm'], g['config'], f(cal.get('phi_gauss_proxy'), 3),
                f(cal.get('q_deficit'), 3),
                ('%.2fx' % (cal['ratio_phi_over_q']['mean'])
                 if (cal.get('ratio_phi_over_q') or {}).get('mean') else '-'),
                f(s2, 3), f(gp, 3)))
    A('')
    A('### 12.6 Full round-2 per-dataset tables')
    A('')
    for ds, D in DS.items():
        for arm in arms_of(D):
            if arm in ('U', 'Y'):
                continue
            A('#### %s - arm %s' % (ds, arm))
            A('')
            A('| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |')
            A('|---|---|---|---|---|---|---|---|---|---|')
            for g in sorted([g for g in D['groups'] if g['arm'] == arm],
                            key=lambda g: (g.get('init_tag') or '', g['yield_delta'] or 0,
                                           g['yield_lambda'] or 0)):
                ps = g['per_sigma']
                cs = g['cert_slack']['split2']
                cm = '/'.join(f(cs['0.116|%g' % d]['mean'], 3) for d in DELTAS)
                gp = (g['cert_slack'].get('gauss_proxy', {}) or {}).get('0.116|0.01', {}).get('mean')
                al = g.get('allocation') or {}
                A('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s / %s |' % (
                    g['config'], fs(g['test_rmse_raw'], 4),
                    f(ps['0.07']['empirical_yield']['mean'], 3),
                    f(ps['0.116']['empirical_yield']['mean'], 3),
                    f(ps['0.15']['empirical_yield']['mean'], 3),
                    f(ps['0.2']['empirical_yield']['mean'], 3),
                    cm, f(g['phi']['split2']['0.116|0.01']['mean'], 3), f(gp, 3),
                    f(al.get('margin_min'), 3), f(al.get('margin_mean'), 3),
                    f(al.get('margin_max'), 3)))
            A('')
    A('### 12.7 Interpretation')
    A('')
    A('**Short answer: the round-2 fine-tunes remove most of arm Y\'s accuracy')
    A('penalty (2.2-3.0x lower nominal RMSE at empirical yield 1.000), but they do')
    A('*not* recover the rigorous `split2` certificate, and no round-2 arm')
    A('Pareto-dominates arm U.**  The reason is visible in the certificate')
    A('arithmetic and not in the yield: the *differentiable training surrogate* of')
    A('the `split2` bound is 3.2-4.0x larger than the rigorous post-hoc `split2`')
    A('bound, so a model trained against the surrogate stops far short of the')
    A('rigorous certificate.')
    A('')
    A('**1. The fine-tune start is worth 2-3x of RMSE.**  Starting from the')
    A('accurate arm-U checkpoint and applying the same yield penalty for 30 epochs')
    A('gives, at empirical yield 1.000 and sigma = 0.116:')
    A('')
    A('| dataset | arm U (best @ yield>=0.99) | arm Y | Y2a | Y2b | Y2c (scratch) | Y2d (low lr) |')
    A('|---|---|---|---|---|---|---|')
    A('| friedman2 | 1.7508 | 8.4916 | 3.9308 | 4.4028 | 7.5743 | 2.7914 |')
    A('| lms_eq | 0.0477 | 0.1405 | 0.0505 | 0.0507 | 0.0637 | 0.0492 |')
    A('| lasso | (no feasible config) | 0.1244 | (no feasible config) | (no feasible config) | (no feasible config) | (no feasible config) |')
    A('')
    A('So the accuracy penalty of the yield-certified objective drops from')
    A('4.9x to 2.2x (friedman2) and from 2.9x to 1.06x (lms_eq) - on `lms_eq`')
    A('the fine-tuned model is within 3-6 % of the *uncertified* arm-U model while')
    A('its empirical yield is 1.000 instead of 0.999.')
    A('')
    A('**2. The certificate is not recovered, and the reason is the surrogate.**')
    A('At sigma = 0.116, delta = 0.01 the rigorous `split2` bound of the')
    A('fine-tuned models is 0.46-0.49, while the *differentiable surrogate* used')
    A('during training (`split2` with `smooth_tau = 0.05`) is 1.47-1.62 for the')
    A('same checkpoints - a factor 3.2-3.3.  The surrogate is conservative on')
    A('purpose (the Gaussian diagonal quantile over-estimates the log-normal')
    A('tail, and the off-diagonal part is paid for with a Bernstein bound), but')
    A('that means the training objective asks for `lambda_min(M_nominal) > 1.5`')
    A('where the certificate only needs `> 0.5`.  The fine-tunes reach')
    A('`lambda_min(M_nominal) = 0.20-0.37` (the margin itself; their `a^T a` part')
    A('stays numerically singular at 0.00-0.14) and therefore end up with a')
    A('`split2` slack of -0.07 to -0.52: *empirically* stable (1000-die yield')
    A('1.000) but *not* certified.  The one round-2 arm that is certified is Y2c,')
    A('the from-scratch run, and only on friedman2 (slack +0.385 at sigma = 0.116,')
    A('RMSE 7.57) - it buys the certificate the way arm Y does, by growing the')
    A('margin to 0.75, and it pays the usual price.')
    A('')
    A('**3. The learning rate is a second, independent lever.**  At lr = 3e-3')
    A('Adam\'s step size (lr per step, independent of the gradient scale) is large')
    A('enough to move a *converged* arm-U model: the validation RMSE of the')
    A('fine-tunes is already 4.7x worse after **one** epoch (0.0047 -> 0.0221 on')
    A('friedman2), and the best validation epoch of every round-2 fine-tune is')
    A('epoch 0-2.  The diagnostic arm Y2d (lr 3e-4, 70 epochs) keeps the')
    A('accuracy of the start much better (friedman2 RMSE 2.79 instead of 8.85 at')
    A('the same lambda = 0.1) but does not change the certification picture: the')
    A('surrogate still dominates the loss, and the rigorous `split2` slack stays')
    A('negative (-0.30).  The trade-off curve is therefore not limited by the')
    A('schedule but by *where the objective asks the model to sit*.')
    A('')
    A('**4. On `lasso` no round-2 arm helps.**  Every arm-U lasso checkpoint has')
    A('an enormous crossbar (mean |W_ii| = 3.55), so every die is unstable at')
    A('every margin; a 30-epoch fine-tune cannot repair that (all round-2 lasso')
    A('runs have yield 0.000 at every sigma, and the rigorous slacks are -0.6 to')
    A('-4.9).  The only way to get a stable lasso model is to *train* it with the')
    A('certificate in the objective from scratch, which is exactly what arm Y')
    A('does (yield 1.000 at RMSE 0.124).  Note that the arm-U lasso checkpoints')
    A('are also the ones with the *best nominal* RMSE (0.043), so the lasso')
    A('round-2 arms are not a Pareto improvement over arm U either - they simply')
    A('inherit its (zero-yield) operating point.')
    A('')
    A('**5. The fine-tunes do not re-allocate the margin.**  The learned margins')
    A('of Y2a/Y2b/Y2d stay at the arm-U value with a tiny spread')
    A('(mean 0.202-0.227, CV 0.002-0.034, versus CV 0.09-0.26 for arm Y): the')
    A('fine-tune has no reason to move a margin that is already uniform, and the')
    A('per-unit margin is not the mechanism that buys the stability.  What the')
    A('fine-tune does change is the crossbar: mean |W_ii| drops from 0.25 (arm U)')
    A('to 0.10-0.19 (Y2a/Y2b/Y2d) and the leak from 0.45 to 0.42-0.47, i.e. the')
    A('penalty buys stability the same way as in round 1 (a smaller crossbar),')
    A('just less aggressively, because it starts from a model that already has a')
    A('small crossbar and because the surrogate is the only thing that moves.')
    A('A side observation: unlike arm Y (0.7 % of the units meet the per-unit')
    A('diagonal requirement `m_i >= r_i`), the round-2 fine-tunes meet it for')
    A('55-88 % of the units (friedman2/lms_eq) because their crossbar is small;')
    A('the binding constraint is the *global* off-diagonal part of the')
    A('perturbation, not the per-unit margin.')
    A('')
    A('**6. `gauss_proxy` is a predictor, not a certificate - and it must stay')
    A('that way.**  On the trained checkpoints its `Phi` is 1.3-3.0x (median')
    A('~2.1x) the empirical 1-delta quantile of the eigenvalue deficit, so it is')
    A('a *safe but loose* predictor of the deficit (on a small random model it is')
    A('within 1.2-1.5x, which is the regime the new unit test pins down).  Its')
    A('*slack*, however, must not be read as a stability certificate: for the')
    A('arm-U checkpoints it is already positive at margins 0.5/0.75 (friedman2)')
    A('where the empirical yield is 0.000, because the proxy only models the')
    A('random part of the mismatch and ignores the deterministic mean shift of')
    A('the log-normal inflation (`W -> e^{sigma^2/2} W`).  A useful extension')
    A('would be to add that mean shift to the proxy; as implemented here the')
    A('proxy is only used as a training objective and as a predictor.')
    A('')
    A('**7. What would actually close the gap.**  In order of expected effect:')
    A('(i) make the *training* objective the rigorous bound instead of its 3.3x')
    A('surrogate (or calibrate the surrogate against the rigorous evaluation, which')
    A('is possible because the rigorous path is available); (ii) re-introduce a')
    A('data term that the yield penalty cannot swamp - the Huber term is O(0.005)')
    A('while `lambda * penalty` is O(0.1-1), so the objective is currently almost')
    A('purely "maximise the slack"; (iii) train longer at a fine-tuning learning')
    A('rate so that the margin can grow to the level the rigorous bound needs.')
    A('None of these is tested here: round 2 answers the question it was asked')
    A('and the answer is that the *fine-tuning start alone* recovers most of the')
    A('accuracy but none of the certificate.')
    A('')
    A('### 12.8 Threats to validity')
    A('')
    A('* The round-2 arms use the *same* arm-U checkpoints as round 1, so the')
    A('  fine-tunes inherit their operating point; on `lasso` that point is')
    A('  unusable (yield 0) and no amount of fine-tuning rescues it.')
    A('* One fine-tune per (dataset, arm, config, seed) with a single learning')
    A('  rate; the differences between Y2a/Y2b/Y2d (1.6x in RMSE) are larger')
    A('  than the seed spread (+-0.25 on 2.79), but the Y2a vs Y2b difference on')
    A('  `lms_eq` (0.0505 vs 0.0507) is *not* significant.')
    A('* Y2d (lr 3e-4, 70 epochs) is a **diagnostic arm added beyond the')
    A('  specified round-2 grid**; it isolates the effect of the learning rate')
    A('  and is reported separately from the specified arms.')
    A('* The `split2` certificate is still evaluated on the same checkpoint that')
    A('  produced the empirical yield, and the empirical yield is a 1000-die')
    A('  Monte-Carlo estimate, so a slack of -0.07 (the closest any round-2')
    A('  fine-tune gets) is within the noise of the certificate itself.')
    A('* `gauss_proxy` was calibrated against the empirical deficit of the')
    A('  *nominal* operator; it ignores the mean shift of the log-normal')
    A('  mismatch, which is why its slack is not a certificate.')
    A('')
    return out


def main():
    S = json.load(open(os.path.join(RUN_DIR, 'summary.json')))
    DS = S['datasets']
    out = []
    A = out.append
    A('# Yield-vs-accuracy Pareto sweep (Claim 1, Step 1B)')
    A('')
    A('Everything below is produced by `runs/pareto/aggregate.py` from the 108 finished')
    A('runs of `runs/pareto/launch.py` (round 1: sections 1-11) and the 93 runs of')
    A('`runs/pareto/launch_r2.py` (round 2: section 12) and is stored machine-readable')
    A('in `runs/pareto/summary.json`.  All entries are a mean +- population std over')
    A('the three seeds (0, 1, 2) unless stated otherwise.')
    A('')
    A('**Short answer: arm Y (yield-certified training with learnable per-unit margin)')
    A('is the only arm that is *certified*, but it does _not_ Pareto-dominate arm U.**')
    A('On `friedman2` and `lms_eq` arm U is strictly better at every operating point')
    A('that matters; on `lasso` the uniform-margin arm has no feasible operating point')
    A('at all (yield 0.000 everywhere) and arm Y is the only usable arm.  See section 11.')
    A('')
    A('**Round 2 (section 12): fine-tuning the accurate arm-U checkpoint with the')
    A('yield objective removes most of arm Y\'s accuracy penalty (friedman2 RMSE')
    A('8.49 -> 2.79-4.40, lms_eq 0.1405 -> 0.0492-0.0507 at empirical yield 1.000) but')
    A('it does *not* recover the rigorous `split2` certificate, and no round-2 arm')
    A('Pareto-dominates arm U.**  The blocking reason is that the *differentiable')
    A('training surrogate* of the bound is 3.2-4.0x more conservative than the')
    A('rigorous post-hoc bound, so a model trained against the surrogate stops')
    A('short of the certificate.')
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
    A('Round-1 arms U and Y are described in section 1; the round-2 arms Y2a/Y2b/Y2c')
    A('are described in section 12.')
    A('')
    A('| dataset | arm | best nominal test RMSE (raw) with empirical yield >= 0.99 @ sigma=0.116 | config | split2-certified @ sigma=0.116, delta=0.01? |')
    A('|---|---|---|---|---|')
    for ds, D in DS.items():
        for arm in arms_of(D):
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
            for arm in arms_of(D):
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
        for arm in arms_of(D):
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
            sel = D['selectivity'].get(arm, {})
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
    out += round2_section(S, DS)
    open(os.path.join(RUN_DIR, 'README.md'), 'w').write('\n'.join(out) + '\n')
    print('wrote README.md (%d lines)' % len(out))


if __name__ == '__main__':
    sys.exit(main())
