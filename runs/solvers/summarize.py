import json
for m in ('0.2', '0.05', '0.02'):
    d = json.load(open(f'runs/solvers/m{m}_val.json'))
    print('margin', m)
    for k, v in d['solvers'].items():
        s = v['stats']
        print('  %-30s mean %6.1f p95 %5.0f max %5.0f caps %4d  max|du| %.1e' % (k, s['mean'], s['p95'], s['max'], s['cap_hits'], v['max_abs_u_err']))
