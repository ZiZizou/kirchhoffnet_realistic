import json, glob, os
B = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(B, 'output', 'eval_*.json'))):
    d = json.load(open(f))
    print('==', os.path.basename(f))
    def show(o, pre=''):
        if isinstance(o, dict):
            flat = {k: v for k, v in o.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)}
            if flat and any(k in flat for k in ('mean', 'rmse_orig', 'nominal_rmse', 'worst', 'std')):
                print('  ', pre, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in flat.items()})
            for k, v in o.items():
                if isinstance(v, (dict, list)) and k not in ('per_die', 'dies_rmse', 'values'):
                    show(v, pre + '/' + str(k))
        elif isinstance(o, list) and o and isinstance(o[0], dict):
            for i, v in enumerate(o):
                show(v, pre + f'[{i}]')
    show(d)
    for k in ('nominal', 'nominal_rmse_orig', 'trainable_parameters'):
        if k in d:
            print('  ', k, d[k])
