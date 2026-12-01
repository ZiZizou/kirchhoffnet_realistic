"""Plot test RMSE against area, energy and calibration bits from eval_trim.py JSON files.

One column per sigma. Panels: RMSE vs total area, RMSE vs total energy, RMSE vs calibration bits.
Curves:
  * untrimmed wide (k=0, per-die readout refit): one curve over n.
  * trimmed narrow (k>0): one curve per (n, k) family, points ordered by k.
Points with empirical yield below --min-yield are drawn hollow.

Usage:
  python runs/width_vs_precision/plot.py out/*.json --out runs/width_vs_precision/claim2.png
"""
import argparse, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_records(paths):
    recs = []
    for p in paths:
        with open(p) as f:
            js = json.load(f)
        for res in js.get('results', []):
            for r in res['records']:
                recs.append(r)
    return recs


def rmse_of(r, metric):
    # Stable-die mean of raw RMSE; refit records carry the refit stats under the same key.
    q = r['rmse_raw_stable']
    return q['mean'], q


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('jsons', nargs='+')
    p.add_argument('--out', default='runs/width_vs_precision/claim2_rmse_vs_cost.png')
    p.add_argument('--min-yield', type=float, default=0.5)
    p.add_argument('--metric', default='mean', choices=['mean', 'median', 'q90'])
    a = p.parse_args(argv)
    recs = load_records(a.jsons)
    sigmas = sorted({r['sigma'] for r in recs})
    fig, axes = plt.subplots(len(sigmas), 3, figsize=(13, 3.6 * len(sigmas)), squeeze=False)
    xkeys = [('area_total_um2', 'total area (um$^2$)', lambda r: r['energy']['area_total_um2']),
             ('energy_total_J', 'energy per inference (J)', lambda r: r['energy']['energy_total_J']),
             ('calib_bits_total', 'calibration bits', lambda r: r['calib_bits_total'])]
    for row, sg in enumerate(sigmas):
        sub = [r for r in recs if r['sigma'] == sg]
        for col, (_, xlabel, xf) in enumerate(xkeys):
            ax = axes[row][col]
            # untrimmed wide: k=0, refit=True, one curve over n
            wide = sorted([r for r in sub if r['k'] == 0 and r['refit']], key=lambda r: r['n'])
            if wide:
                ax.plot([xf(r) for r in wide], [r['rmse_raw_stable'][a.metric] for r in wide],
                        'k-o', label='untrimmed, refit (k=0)')
                for r in wide:
                    ax.annotate(f"n={r['n']}", (xf(r), r['rmse_raw_stable'][a.metric]), fontsize=7)
            # trimmed narrow: refit=True, k>0, one curve per n
            for n in sorted({r['n'] for r in sub if r['k'] > 0}):
                pts = sorted([r for r in sub if r['n'] == n and r['k'] > 0 and r['refit']], key=lambda r: r['k'])
                if not pts:
                    continue
                line, = ax.plot([xf(r) for r in pts], [r['rmse_raw_stable'][a.metric] for r in pts],
                                '-s', label=f'trimmed n={n}, refit')
                for r in pts:
                    hollow = r['empirical_yield'] < a.min_yield
                    ax.scatter([xf(r)], [r['rmse_raw_stable'][a.metric]], s=28,
                               facecolors='none' if hollow else line.get_color(), edgecolors=line.get_color())
                    ax.annotate(f"k={r['k']}", (xf(r), r['rmse_raw_stable'][a.metric]), fontsize=6)
            ax.set_xlabel(xlabel); ax.set_ylabel(f'test RMSE raw ({a.metric}, stable dies)')
            ax.set_xscale('log'); ax.set_yscale('log')
            if col == 0:
                ax.set_title(f'sigma = {sg:g}')
            ax.grid(True, which='both', alpha=.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(json.dumps({'wrote': os.path.abspath(a.out), 'records': len(recs), 'sigmas': sigmas}))


if __name__ == '__main__':
    main()
