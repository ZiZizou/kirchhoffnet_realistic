import json, glob
for f in sorted(glob.glob('runs/robust/mc_aware/*.json')):
    d = json.load(open(f))
    print(f)
    def walk(o, pre=''):
        if isinstance(o, dict):
            if 'nominal' in o:
                print('  ', pre, 'nominal', o['nominal'])
            for k, v in o.items():
                if k in ('dies', 'per_die'):
                    continue
                if isinstance(v, dict) and any(isinstance(x, (int, float)) for x in v.values()) and k not in ('nominal',):
                    print('  ', pre + '/' + k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if not isinstance(vv, (list, dict))})
                walk(v, pre + '/' + k)
    walk(d)
