#!/usr/bin/env python
"""Job pool for the yield-vs-accuracy Pareto sweep (Claim 1, Step 1B).

Usage (from the repo root):

    python runs/pareto/launch.py                 # run (or resume) the whole sweep
    python runs/pareto/launch.py --dry-run       # only print the job table
    python runs/pareto/launch.py --max-jobs 20   # cap the number of jobs launched

Every job is one ``python -m cmos_mondeq.train`` invocation with 4 threads.
Jobs whose ``--out-json`` already exists are skipped, so the sweep is fully
resumable (re-running the launcher only fills the gaps).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RUN_DIR = os.path.join(ROOT, 'runs', 'pareto')
CKPT_DIR = os.path.join(RUN_DIR, 'ckpt')
LOG_DIR = os.path.join(RUN_DIR, 'logs')
PY = '/home/annaik/miniconda3/bin/python'

DATASETS = ['friedman2', 'lms_eq', 'lasso']
SEEDS = [0, 1, 2]
HIDDEN = 32
MARGINS_U = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75]
YIELD_DELTAS = [0.05, 0.01, 0.001]
YIELD_LAMBDAS = [0.1, 1.0]
# Training budget: chosen from the Task-2 pilot (runs/pilot/README.md):
# lr = 3e-3 (best on all three datasets) and 70 epochs (the validation RMSE has
# plateaued within 2 % by epoch 66-89 in the 100-epoch pilot).
LR = float(os.environ.get('PARETO_LR', '0.003'))
EPOCHS = int(os.environ.get('PARETO_EPOCHS', '70'))
THREADS = 4
MAX_CONCURRENT = 10

EVAL_ARGS = ['--eval-dies', '1000', '--eval-rmse-dies', '50',
             '--eval-sigmas', '0.07,0.116,0.15,0.20', '--eval-components', 'W,leak',
             '--eval-readout-refit', '--eval-max-iter', '40',
             '--eval-test-samples', '2000']


def _fmt(x):
    return ('%g' % float(x)).replace('.', 'p')


def build_jobs():
    """Return the full list of jobs (dicts) in a deterministic order."""
    jobs = []
    for ds in DATASETS:
        for seed in SEEDS:
            for m in MARGINS_U:            # arm U: uniform (scalar) margin
                name = 'U_%s_m%s_s%d' % (ds, _fmt(m), seed)
                jobs.append({'name': name, 'dataset': ds, 'seed': seed, 'arm': 'U',
                             'margin': m, 'yield_lambda': 0.0, 'yield_delta': None,
                             'args': ['--margin', repr(m)]})
            for d in YIELD_DELTAS:         # arm Y: learnable, yield-certified
                for lam in YIELD_LAMBDAS:
                    name = 'Y_%s_d%s_l%s_s%d' % (ds, _fmt(d), _fmt(lam), seed)
                    jobs.append({'name': name, 'dataset': ds, 'seed': seed, 'arm': 'Y',
                                 'margin': 0.1, 'yield_lambda': lam, 'yield_delta': d,
                                 'args': ['--learn-margin', '--margin-min', '0.01',
                                          '--margin', '0.1', '--margin-l1', '0.01',
                                          '--yield-kind', 'split', '--yield-sigma', '0.116',
                                          '--yield-delta', repr(d), '--yield-lambda', repr(lam)]})
    return jobs


def command_for(job):
    cmd = [PY, '-m', 'cmos_mondeq.train',
           '--dataset', job['dataset'], '--hidden', str(HIDDEN),
           '--seed', str(job['seed']), '--lr', repr(LR), '--epochs', str(EPOCHS),
           '--batch', '256', '--grad', 'ift-dense', '--threads', str(THREADS)]
    cmd += job['args']
    cmd += EVAL_ARGS
    cmd += ['--checkpoint', os.path.join('runs/pareto/ckpt', job['name'] + '.pt'),
            '--out-json', os.path.join('runs/pareto', job['name'] + '.json')]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--max-jobs', type=int, default=0, help='0 = no cap')
    ap.add_argument('--max-concurrent', type=int, default=MAX_CONCURRENT)
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--seeds', default=','.join(str(s) for s in SEEDS))
    args = ap.parse_args(argv)

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    keep_ds = set(s.strip() for s in args.datasets.split(',') if s.strip())
    keep_seed = set(int(s) for s in args.seeds.split(',') if s.strip())
    jobs = [j for j in build_jobs() if j['dataset'] in keep_ds and j['seed'] in keep_seed]

    todo = []
    for j in jobs:
        out = os.path.join(RUN_DIR, j['name'] + '.json')
        if os.path.exists(out):
            try:
                with open(out) as f:
                    json.load(f)
                j['status'] = 'done'
                continue
            except Exception:
                pass
        j['status'] = 'todo'
        todo.append(j)

    manifest = {'lr': LR, 'epochs': EPOCHS, 'hidden': HIDDEN, 'threads': THREADS,
                'max_concurrent': args.max_concurrent, 'n_jobs': len(jobs),
                'jobs': [{'name': j['name'], 'dataset': j['dataset'], 'seed': j['seed'],
                          'arm': j['arm'], 'margin': j['margin'],
                          'yield_lambda': j['yield_lambda'], 'yield_delta': j['yield_delta'],
                          'command': command_for(j)} for j in jobs]}
    with open(os.path.join(RUN_DIR, 'jobs.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    print('[launch] %d jobs, %d already done, %d to run' %
          (len(jobs), len(jobs) - len(todo), len(todo)), flush=True)
    if args.dry_run:
        for j in todo:
            print('  ', ' '.join(command_for(j)))
        return 0
    if args.max_jobs:
        todo = todo[:args.max_jobs]

    lock = threading.Lock()
    state = {'done': 0, 'fail': 0, 't0': time.time()}

    def run_one(j):
        cmd = command_for(j)
        log = os.path.join(LOG_DIR, j['name'] + '.log')
        env = dict(os.environ)
        env['OMP_NUM_THREADS'] = str(THREADS)
        env['MKL_NUM_THREADS'] = str(THREADS)
        env['OPENBLAS_NUM_THREADS'] = str(THREADS)
        t0 = time.time()
        with open(log, 'w') as lf:
            lf.write('# ' + ' '.join(cmd) + '\n')
            lf.flush()
            rc = subprocess.call(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
        with lock:
            if rc == 0:
                state['done'] += 1
                tag = 'OK  '
            else:
                state['fail'] += 1
                tag = 'FAIL(rc=%d)' % rc
            print('[launch] %s %s  %.1f s  (%d done, %d fail, %.1f min elapsed)' %
                  (tag, j['name'], dt, state['done'], state['fail'],
                   (time.time() - state['t0']) / 60), flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
        list(ex.map(run_one, todo))
    print('[launch] finished: %d ok, %d failed, %.1f min' %
          (state['done'], state['fail'], (time.time() - state['t0']) / 60), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
