import json, glob, statistics as st
def fin(f):
    for line in open(f):
        if line.startswith('{"final_evaluation"'):
            return json.loads(line)['final_evaluation']
    return None
rows = {}
for f in sorted(glob.glob('runs/f2_rerun/*.log')):
    e = fin(f); name = f.split('/')[-1][:-4]
    if e is None:
        print(name, 'NOT DONE'); continue
    rows[name] = e
    print('%-18s params %d val %.5f/%.6f test %.5f/%.6f ep %d caps %d minm %.4f' % (
        name, e['parameter_count'], e['best_val_rmse_raw'], e['best_val_rmse_normalized'],
        e['test_rmse_raw'], e['test_rmse_normalized'], e['best_epoch'], e['max_cap_hits'], e['min_structural_margin']))
seeds = [rows[k] for k in rows if k.startswith('u_lr01')]
if len(seeds) == 3:
    for key in ('best_val_rmse_raw', 'best_val_rmse_normalized', 'test_rmse_raw', 'test_rmse_normalized'):
        v = [s[key] for s in seeds]
        print('MEAN', key, '%.6f +- %.6f' % (st.mean(v), st.stdev(v)))
