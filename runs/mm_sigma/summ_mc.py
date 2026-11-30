import json, glob, os
print('%-14s %6s %8s %8s %8s %8s %6s' % ('ckpt', 'evalσ', 'nominal', 'MCmean', 'MCworst', 'mmean', 'cert+'))
rows = []
for f in sorted([g for g in glob.glob("runs/mm_sigma/mc/*.json") if not g.endswith("summary.json")]):
    d = json.load(open(f)); name = os.path.basename(f)[:-5]
    for sc, r in d['results'].items():
        a = r['aggregate']
        row = (name, r['sigma_gm'], r['nominal']['rmse_raw'], a['rmse_raw']['mean'], a['rmse_raw']['worst'],
               a['structural_margin_realized']['mean'], r['positive_margin_fraction'])
        rows.append(row)
        print('%-14s %5.1f%% %8.3f %8.3f %8.3f %8.4f %5.0f%%' % (row[0], 100 * row[1], row[2], row[3], row[4], row[5], 100 * row[6]))
json.dump(rows, open('runs/mm_sigma/mc/summary.json', 'w'), indent=1)
