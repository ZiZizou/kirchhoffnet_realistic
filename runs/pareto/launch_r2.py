#!/usr/bin/env python
"""Job pool for the round-2 sweep: closing arm Y's accuracy gap.

Round 1 (runs/pareto/launch.py) showed that the yield-certified arm (arm Y)
is the only arm that is *certified*, but it pays a 2.9-4.9x nominal-RMSE
penalty.  Round 2 asks whether that penalty can be reduced:

  * **Y2a** - fine-tune the *uniform-margin* model of arm U (the accurate one)
    for 30 epochs with the **rigorous** `split2` yield certificate, a learnable
    per-unit margin (initialised at the checkpoint's scalar margin) and a
    5-epoch warm-up of the yield penalty;
  * **Y2b** - same fine-tune, but the yield penalty uses the **non-rigorous**
    calibrated `gauss_proxy` predictor (much tighter than `split2`);
  * **Y2c** - the same objective trained **from scratch** (70 epochs) with a
    weak yield weight, as a control for "the fine-tune start is what helps".

Usage (from the repo root):

    python runs/pareto/launch_r2.py                  # run (or resume) the sweep
    python runs/pareto/launch_r2.py --dry-run        # only print the job table
    python runs/pareto/launch_r2.py --max-jobs 7     # cap the number of jobs
    python runs/pareto/launch_r2.py --seeds 0,1      # restrict the seeds

Every job is one ``python -m cmos_mondeq.train`` invocation with 4 threads.
Jobs whose ``--out-json`` already exists are skipped, so the sweep is fully
resumable (re-running the launcher only fills the gaps).  Outputs are
``runs/pareto/R2_<arm>_<dataset>_<cfg>_s<seed>.json`` and the matching
checkpoints in ``runs/pareto/ckpt/``.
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
LR = float(os.environ.get('PARETO_LR', '0.003'))
THREADS = 4
MAX_CONCURRENT = 7          # 7 x 4 = 28 threads (the rest of the box is busy)

# fine-tuning budget: 30 epochs (the checkpoint is already at the round-1
# optimum, so a short warm-started schedule is enough), 70 epochs from scratch.
FT_EPOCHS = int(os.environ.get('R2_FT_EPOCHS', '30'))
SCRATCH_EPOCHS = int(os.environ.get('R2_SCRATCH_EPOCHS', '70'))
WARMUP = 5

# the uniform-margin checkpoints the fine-tunes start from.  On lasso the
# uniform-margin arm has yield 0 at every margin, so the *best nominal*
# checkpoint (m = 0.05) is added as a second starting point.
INIT_MARGIN = {'friedman2': ['m0p2'], 'lms_eq': ['m0p2'], 'lasso': ['m0p2', 'm0p05']}
INIT_MARGIN_VALUE = {'m0p2': 0.2, 'm0p05': 0.05}

# Y2a: rigorous split2 certificate, two yield weights
Y2A_LAMBDAS = [0.01, 0.1]
Y2A_DELTA = 0.01
# Y2b: calibrated (non-rigorous) gauss_proxy, two deltas x two weights
Y2B_DELTAS = [0.01, 0.001]
Y2B_LAMBDAS = [0.1, 1.0]
# Y2c: from scratch, weak weight
Y2C_LAMBDA = 0.01
Y2C_DELTA = 0.01

# Y2d (diagnostic, not part of the specified round-2 grid): the same fine-tune as
# Y2a but with a *fine-tuning* learning rate and a longer schedule.  At
# lr = 3e-3 Adam's step size (lr, independent of the gradient scale) destroys the
# arm-U accuracy within the first epoch, so the 30-epoch fine-tune can never be
# better than its (damaged) starting point.  This arm isolates that effect.
Y2D_LR = float(os.environ.get('R2_LOWLR', '0.0003'))
Y2D_EPOCHS = int(os.environ.get('R2_LOWLR_EPOCHS', '70'))
Y2D_LAMBDA = 0.1
Y2D_DELTA = 0.01

EVAL_ARGS = ['--eval-dies', '1000', '--eval-rmse-dies', '50',
             '--eval-sigmas', '0.07,0.116,0.15,0.20', '--eval-components', 'W,leak',
             '--eval-readout-refit', '--eval-max-iter', '40',
             '--eval-test-samples', '2000']


def _fmt(x):
    return ('%g' % float(x)).replace('.', 'p')


def init_checkpoint(ds, seed, tag):
    """Path of the arm-U checkpoint the fine-tune starts from."""
    return os.path.join('runs/pareto/ckpt', 'U_%s_%s_s%d.pt' % (ds, tag, seed))


def build_jobs():
    """Return the full list of round-2 jobs (dicts) in a deterministic order."""
    jobs = []
    for ds in DATASETS:
        for seed in SEEDS:
            for tag in INIT_MARGIN[ds]:
                base = ['--learn-margin', '--margin-min', '0.01',
                        '--margin', repr(INIT_MARGIN_VALUE[tag]), '--margin-l1', '0',
                        '--init-checkpoint', init_checkpoint(ds, seed, tag),
                        '--yield-sigma', '0.116']
                for lam in Y2A_LAMBDAS:            # Y2a: rigorous split2
                    name = 'R2_Y2a_%s_%s_d%s_l%s_s%d' % (ds, tag, _fmt(Y2A_DELTA),
                                                         _fmt(lam), seed)
                    jobs.append({'name': name, 'dataset': ds, 'seed': seed, 'arm': 'Y2a',
                                 'init_tag': tag, 'epochs': FT_EPOCHS, 'lr': LR,
                                 'yield_lambda': lam, 'yield_delta': Y2A_DELTA,
                                 'args': base + ['--yield-kind', 'split2',
                                                 '--yield-delta', repr(Y2A_DELTA),
                                                 '--yield-lambda', repr(lam),
                                                 '--yield-warmup', str(WARMUP)]})
                for d in Y2B_DELTAS:               # Y2b: calibrated gauss_proxy
                    for lam in Y2B_LAMBDAS:
                        name = 'R2_Y2b_%s_%s_d%s_l%s_s%d' % (ds, tag, _fmt(d),
                                                             _fmt(lam), seed)
                        jobs.append({'name': name, 'dataset': ds, 'seed': seed, 'arm': 'Y2b',
                                     'init_tag': tag, 'epochs': FT_EPOCHS, 'lr': LR,
                                     'yield_lambda': lam, 'yield_delta': d,
                                     'args': base + ['--yield-kind', 'gauss_proxy',
                                                     '--yield-delta', repr(d),
                                                     '--yield-lambda', repr(lam),
                                                     '--yield-warmup', str(WARMUP)]})
            # Y2c: from scratch
            name = 'R2_Y2c_%s_scratch_d%s_l%s_s%d' % (ds, _fmt(Y2C_DELTA),
                                                      _fmt(Y2C_LAMBDA), seed)
            jobs.append({'name': name, 'dataset': ds, 'seed': seed, 'arm': 'Y2c',
                         'init_tag': 'scratch', 'epochs': SCRATCH_EPOCHS, 'lr': LR,
                         'yield_lambda': Y2C_LAMBDA, 'yield_delta': Y2C_DELTA,
                         'args': ['--learn-margin', '--margin-min', '0.01', '--margin', '0.2',
                                  '--margin-l1', '0', '--yield-kind', 'split2',
                                  '--yield-sigma', '0.116', '--yield-delta', repr(Y2C_DELTA),
                                  '--yield-lambda', repr(Y2C_LAMBDA)]})
            # Y2d: diagnostic fine-tune at a fine-tuning learning rate
            for tag in INIT_MARGIN[ds]:
                name = 'R2_Y2d_%s_%s_d%s_l%s_lr%s_s%d' % (
                    ds, tag, _fmt(Y2D_DELTA), _fmt(Y2D_LAMBDA),
                    ('%g' % Y2D_LR).replace('.', 'p'), seed)
                jobs.append({'name': name, 'dataset': ds, 'seed': seed, 'arm': 'Y2d',
                             'init_tag': tag, 'epochs': Y2D_EPOCHS, 'lr': Y2D_LR,
                             'yield_lambda': Y2D_LAMBDA, 'yield_delta': Y2D_DELTA,
                             'args': ['--learn-margin', '--margin-min', '0.01',
                                      '--margin', repr(INIT_MARGIN_VALUE[tag]),
                                      '--margin-l1', '0',
                                      '--init-checkpoint', init_checkpoint(ds, seed, tag),
                                      '--yield-sigma', '0.116', '--yield-kind', 'split2',
                                      '--yield-delta', repr(Y2D_DELTA),
                                      '--yield-lambda', repr(Y2D_LAMBDA),
                                      '--yield-warmup', str(WARMUP)]})
    return jobs


def command_for(job):
    cmd = [PY, '-m', 'cmos_mondeq.train',
           '--dataset', job['dataset'], '--hidden', str(HIDDEN),
           '--seed', str(job['seed']), '--lr', repr(job.get('lr', LR)),
           '--epochs', str(job['epochs']),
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
    ap.add_argument('--arms', default='Y2a,Y2b,Y2c',
                    help='comma-separated list of arms to run (Y2a,Y2b,Y2c,Y2d)')
    args = ap.parse_args(argv)

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    keep_ds = set(s.strip() for s in args.datasets.split(',') if s.strip())
    keep_seed = set(int(s) for s in args.seeds.split(',') if s.strip())
    keep_arm = set(s.strip() for s in args.arms.split(',') if s.strip())
    jobs = [j for j in build_jobs() if j['dataset'] in keep_ds and j['seed'] in keep_seed
            and j['arm'] in keep_arm]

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

    manifest = {'lr': LR, 'hidden': HIDDEN, 'threads': THREADS,
                'max_concurrent': args.max_concurrent, 'n_jobs': len(jobs),
                'ft_epochs': FT_EPOCHS, 'scratch_epochs': SCRATCH_EPOCHS,
                'warmup': WARMUP, 'init_margins': INIT_MARGIN,
                'jobs': [{'name': j['name'], 'dataset': j['dataset'], 'seed': j['seed'],
                          'arm': j['arm'], 'init_tag': j['init_tag'],
                          'epochs': j['epochs'],
                          'yield_lambda': j['yield_lambda'], 'yield_delta': j['yield_delta'],
                          'command': command_for(j)} for j in jobs]}
    with open(os.path.join(RUN_DIR, 'jobs_r2.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    print('[launch-r2] %d jobs, %d already done, %d to run' %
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
            print('[launch-r2] %s %s  %.1f s  (%d done, %d fail, %.1f min elapsed)' %
                  (tag, j['name'], dt, state['done'], state['fail'],
                   (time.time() - state['t0']) / 60), flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
        list(ex.map(run_one, todo))
    print('[launch-r2] finished: %d ok, %d failed, %.1f min' %
          (state['done'], state['fail'], (time.time() - state['t0']) / 60), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
