import json, os
os.chdir('/home/annaik/Documents/DEQ_experiments/runs/pareto')
S = json.load(open('summary.json'))
DS = S['datasets']
ARMS = ['U', 'Y', 'Y2a', 'Y2b', 'Y2c', 'Y2d']

print('=== (a)/(b) best nominal RMSE with empirical yield >= 0.99 ===')
for sigma in ('0.116', '0.15', '0.2'):
    print('--- sigma = %s' % sigma)
    for ds, D in DS.items():
        for arm in ARMS:
            b = (D.get('best_at_yield') or {}).get(sigma, {}).get(arm)
            if not b:
                print('  %-10s %-4s  (none)' % (ds, arm))
            else:
                print('  %-10s %-4s  %-28s rmse=%8.4f +- %.4f  norm=%.5f  yield=%.3f' % (
                    ds, arm, b['config'], b['test_rmse_raw'], b['test_rmse_raw_std'],
                    b['test_rmse_normalized'], b['empirical_yield']))

print()
print('=== (c) split2-certified (delta=0.01) ===')
for sigma in ('0.07', '0.116'):
    print('--- sigma = %s' % sigma)
    for ds, D in DS.items():
        for arm in ARMS:
            cfgs = ((D.get('certified') or {}).get(sigma, {}).get(arm, {}) or {}).get('delta_0.01') or []
            strict = [c for c in cfgs if c['certified_all']]
            if not strict:
                sl = '; '.join('%s %.3f (%d/%d)' % (c['config'], c['slack_mean'] or 0,
                                                   c['n_certified'], c['n_seeds']) for c in cfgs)
                print('  %-10s %-4s  none certified   [%s]' % (ds, arm, sl))
            else:
                best = min(strict, key=lambda c: c['test_rmse_raw'])
                print('  %-10s %-4s  certified: %-45s best rmse=%8.4f +- %.4f yield=%.3f' % (
                    ds, arm, ','.join(c['config'] for c in strict), best['test_rmse_raw'],
                    best['test_rmse_raw_std'], best['empirical_yield']))

print()
print('=== (d) dominance vs arm U ===')
for ds, D in DS.items():
    for sigma in ('0.07', '0.116', '0.15', '0.2'):
        da = (D.get('dominance_all') or {}).get(sigma, {})
        pair = da.get('pair') or {}
        parts = []
        for arm in ARMS[2:]:
            pu = pair.get('%s>U' % arm) or {}
            puY = pair.get('U>%s' % arm) or {}
            if pu.get('n_b') is None:
                continue
            parts.append('%s: domU=%s(%d/%d) domByU=%s' % (
                arm, 'ALL' if pu.get('a_dominates_b_all') else ('some' if pu.get('a_dominates_b_any') else 'no'),
                pu.get('n_b_dominated', 0), pu.get('n_b', 0),
                'ALL' if puY.get('a_dominates_b_all') else ('some' if puY.get('a_dominates_b_any') else 'no')))
        print('  %-10s sigma=%-6s %s' % (ds, sigma, ' | '.join(parts)))

print()
print('=== Pareto front (all arms) at sigma=0.116 ===')
for ds, D in DS.items():
    for p in ((D.get('dominance_all') or {}).get('0.116', {}) or {}).get('front', []):
        print('  %-10s %-4s %-28s yield=%.3f rmse=%8.4f' % (
            ds, p['arm'], p['config'], p['yield'], p['test_rmse_raw']))

print()
print('=== margin allocation ===')
for ds, D in DS.items():
    print('--- %s' % ds)
    for arm in ARMS:
        sel = D['selectivity'].get(arm) or {}
        al = (D.get('margin_allocation') or {}).get(arm, {})
        if not sel:
            continue
        print('  %-4s m: %s / %s / %s  cv=%s  lam_nom=%s  lam_ataa=%s  |W_ii|=%s  gamma=%s  corr(m,r)=%s  frac(m>=r)=%s' % (
            arm,
            ('%.4f' % sel['margin_min']) if sel.get('margin_min') is not None else '-',
            ('%.4f' % sel['margin_mean']) if sel.get('margin_mean') is not None else '-',
            ('%.4f' % sel['margin_max']) if sel.get('margin_max') is not None else '-',
            ('%.3f' % al['margin_cv']['mean']) if (al.get('margin_cv') or {}).get('mean') is not None else '-',
            ('%.3f' % al['lam_min_nominal']['mean']) if (al.get('lam_min_nominal') or {}).get('mean') is not None else '-',
            ('%.3f' % al['lam_min_ataa']['mean']) if (al.get('lam_min_ataa') or {}).get('mean') is not None else '-',
            ('%.3f' % sel.get('wii_abs_mean')) if sel.get('wii_abs_mean') is not None else '-',
            ('%.3f' % sel.get('gamma_mean')) if sel.get('gamma_mean') is not None else '-',
            ('%.3f' % sel.get('corr_m_r_per_run_mean')) if sel.get('corr_m_r_per_run_mean') is not None else '-',
            ('%.3f' % sel.get('frac_units_m_ge_r')) if sel.get('frac_units_m_ge_r') is not None else '-'))

print()
print('=== gauss_proxy calibration (sigma=0.116, delta=0.01) ===')
for ds, D in DS.items():
    for arm in ARMS:
        for g in sorted([g for g in D['groups'] if g['arm'] == arm],
                        key=lambda g: (g.get('init_tag') or '', g['yield_delta'] or 0, g['yield_lambda'] or 0)):
            cal = g.get('proxy_calib') or {}
            s2 = g['cert_slack']['split2']['0.116|0.01']['mean']
            gp = (g['cert_slack'].get('gauss_proxy') or {}).get('0.116|0.01', {}).get('mean')
            r = (cal.get('ratio_phi_over_q') or {}).get('mean')
            print('  %-10s %-4s %-28s phi_gp=%6.3f  q99=%6.3f  ratio=%5.2f  split2=%7.3f  gp=%7.3f' % (
                ds, arm, g['config'], (cal.get('phi_gauss_proxy') or {}).get('mean') or 0,
                (cal.get('q_deficit') or {}).get('mean') or 0,
                r if r is not None else 0, s2 if s2 is not None else 0,
                gp if gp is not None else 0))
