import json, glob, statistics as st
for f in sorted(glob.glob('bench/results/mlp_tuned*.json')):
    runs = json.load(open(f))['runs']
    by = {}
    for r in runs:
        by.setdefault((r['dataset'], r['lr'], r['batch_size'], r['activation']), []).append(r)
    for k, rs in by.items():
        if len(rs) >= 3:
            v = [r['val_rmse_raw'] for r in rs]; t = [r['test_rmse_raw'] for r in rs]
            print(f, k, rs[0]['params'], 'val raw %.5f +- %.5f  test raw %.5f +- %.5f' % (st.mean(v), st.stdev(v), st.mean(t), st.stdev(t)))
