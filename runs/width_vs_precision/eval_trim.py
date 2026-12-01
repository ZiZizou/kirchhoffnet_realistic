"""Per-OTA k-bit trim model and die evaluation for Claim 2 ("width beats precision").

Claim under test: an untrimmed wide disordered monDEQ plus a per-die linear
readout refit matches or beats a narrower monDEQ whose OTAs are individually
trimmed with k-bit trim DACs, at equal power/area.

Trim model (see README.md, section "Trim model"):
  every OTA-backed multiplicative factor f = exp(sigma*xi) (components W, leak,
  U, readout, skip) is measured and corrected by a k-bit mid-tread DAC covering
  +-R (relative, R = 3*sigma by default). Let e = f - 1 and step = 2R/2^k.
  The trim code is c = clip(step*round(e/step), -R, R). The residual factor is
  f_res = f / (1 + c). To first order f_res - 1 ~ e - c, so the residual is
  uniform on one step with sigma_res = step/sqrt(12), the same law as
  docs/icml_mondeq/why_mismatch_hurts.md section 8. Codes beyond +-R saturate.
  k = 0 means no trim (raw mismatch).

Usage (CLI writes JSON):
  python runs/width_vs_precision/eval_trim.py --ckpt runs/allmm/m025_s069.pt \
      --sigmas 0,0.069,0.116,0.2 --ks 0,2,3,4,5,6 --dies 20 --out out.json
"""
import argparse, json, math, os, sys, time
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'runs', 'power'))

from cmos_mondeq.model import CMOSMonDEQ  # noqa: E402
from cmos_mondeq import train as T         # noqa: E402  (_ridge_refit, load_data, _as_2d_y)
from bench.datasets import rmse_raw        # noqa: E402
import energy_model as EM                  # noqa: E402

COMPONENTS_DEFAULT = ('W', 'leak', 'U', 'readout', 'skip')
DIE_BUFFERS = {'W': '_die', 'leak': '_leak_die', 'U': '_u_die', 'readout': '_readout_die', 'skip': '_skip_die'}
REFIT_BITS = 8            # bits per readout coefficient for the per-die refit (documented assumption)
R_SIGMA_FACTOR = 3.0      # trim range R = 3 * sigma (relative), as specified
DIE_SEED0 = 10000         # same die seeds as cmos_mondeq/train.evaluate_dies
CAL_SAMPLES = 512         # calibration samples from the train split (as train.evaluate_dies)


def _parse_components(components):
    if components is None:
        return COMPONENTS_DEFAULT
    if isinstance(components, str):
        comps = tuple(c.strip() for c in components.split(',') if c.strip())
    else:
        comps = tuple(components)
    unknown = set(comps) - set(DIE_BUFFERS)
    if unknown:
        raise ValueError(f'unknown trim components: {sorted(unknown)}')
    return comps


def trim_range_for(sigma, trim_range=None):
    """Relative trim range R. Default 3*sigma; pass trim_range to fix it."""
    return R_SIGMA_FACTOR * float(sigma) if trim_range is None else float(trim_range)


def trim_factor(f, k, R):
    """Apply a k-bit mid-tread trim over +-R to multiplicative factors f. k=0 is a no-op."""
    if k <= 0:
        return f
    e = f - 1.0
    step = 2.0 * R / (2 ** int(k))
    c = torch.clamp(step * torch.round(e / step), -R, R)   # trim code (saturates outside +-R)
    return f / (1.0 + c)


def trimmed_die(model, seed, sigma, k, components=None, trim_range=None, leak_sigma=None):
    """Draw die `seed` exactly as model.set_die does, then apply the k-bit trim.

    The raw draw is taken from model.set_die itself, so the same seed gives the
    same raw mismatch with or without trim. Only the components listed in
    `components` are drawn and trimmed. The model's die buffers are left set.
    Call model.clear_die() when finished.
    """
    comps = _parse_components(components)
    sigma = float(sigma)
    model.set_die(int(seed), sigma, leak_sigma=sigma if leak_sigma is None else float(leak_sigma), components=comps)
    R = trim_range_for(sigma, trim_range)
    for comp in comps:
        name = DIE_BUFFERS[comp]
        buf = getattr(model, name)
        if buf is None or (torch.is_tensor(buf) and buf.numel() == 0):
            continue  # component absent (e.g. skip without a skip layer)
        setattr(model, name, trim_factor(buf, k, R))
    return model


def load_checkpoint(path):
    """Load a train.py checkpoint. Supports 'model_config' (new) and 'args'-only (old) checkpoints."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    a = ck['args']
    cfg = ck.get('model_config') or {}
    data_name = a['dataset']
    data, _rmse, _fallback = T.load_data(data_name, a.get('seed', 0))
    def _pick(split):
        x = data.get(f'x_{split}', data.get(f'X_{split}'))
        y = data.get(f'y_{split}', data.get(f'y_{split}_norm'))
        return x.float(), T._as_2d_y(y).float()
    xtr, ytr = _pick('train')
    xte, yte = _pick('test')
    stats = data['stats']
    if 'y_mean' in data and 'y_std' in data:
        stats = {**stats, 'y_mean': float(data['y_mean']), 'y_std': float(data['y_std'])}
    d_in = xtr.shape[-1]; d_out = yte.shape[-1]
    kw = dict(
        margin=cfg.get('margin', a.get('margin', .1)),
        gamma0=cfg.get('gamma0', a.get('gamma0', .5)),
        alpha=cfg.get('alpha', a.get('alpha', .01)),
        low_rank=cfg.get('low_rank', a.get('rank')),
        quantize_w=cfg.get('quantize_w', a.get('quantize', False)),
        mismatch_sigma=cfg.get('mismatch_sigma', a.get('mismatch_sigma', 0.)),
        output_compliance=cfg.get('output_compliance', a.get('compliance', False)),
        readout=cfg.get('readout', a.get('readout', 'u')),
        skip=cfg.get('skip', a.get('skip', False)),
        input_scale=cfg.get('input_scale', a.get('input_scale', 1.)),
    )
    hidden = cfg.get('hidden_dim', a.get('hidden', 32))
    model = CMOSMonDEQ(d_in, hidden, d_out, **kw)
    state = {k: v for k, v in ck['model'].items() if k not in ('_die', '_leak_die')}
    state['_die'] = torch.empty(0); state['_leak_die'] = torch.empty(0)
    model.load_state_dict(state)
    model.clear_die(); model.eval()
    return {'ck': ck, 'args': a, 'model': model, 'xtr': xtr, 'ytr': ytr, 'xte': xte, 'yte': yte,
            'stats': stats, 'dataset': data_name}


def _qstats(vals):
    if not vals:
        return {'mean': None, 'median': None, 'q90': None, 'n': 0}
    t = torch.as_tensor(vals, dtype=torch.float64)
    return {'mean': float(t.mean()), 'median': float(t.median()),
            'q90': float(torch.quantile(t, 0.9)), 'n': int(t.numel())}


def energy_cost(model, d_in, d_out, k, analog_in):
    """Energy/area for one configuration from energy_model.end_to_end, plus calibration bits."""
    e = EM.end_to_end(model.n, d_in, d_out, trim_bits=int(k), analog_in=bool(analog_in),
                      margin=float(model.margin))
    n_ota = e['array']['n_ota']
    refit_coeffs = (model.n + 1) * d_out + (d_in * d_out if model.skip_layer is not None else 0)
    return {
        'n_ota': n_ota,
        'energy_total_J': e['energy_J']['total'],
        'energy_trim_J': e['energy_J']['trim'],
        'energy_analog_J': e['energy_J']['analog_settle'],
        'energy_converters_J': e['energy_J']['input_dac'] + e['energy_J']['output_adc'],
        'area_total_um2': e['area_um2']['total'],
        'area_trim_um2': e['area_um2']['trim'],
        'trim_power_W': e['trim']['p_trim_W'],
        'calib_bits_trim': n_ota * int(k),
        'refit_coeffs': refit_coeffs,
        'calib_bits_refit_per_die': refit_coeffs * REFIT_BITS,
        'trim_residual_sigma_model_note': 'residual uses R=3*sigma; energy model trim cost uses its fixed hardware range',
    }


@torch.no_grad()
def _die_row(model, seed, sigma, k, components, trim_R, xte, yte, stats, xcal, ycal, tol, max_iter):
    trimmed_die(model, seed, sigma, k, components=components, trim_range=trim_R)
    W = model.matrix().detach(); g = model.gamma.detach()
    M = torch.diag(g) - model.s_max * (W + W.T) / 2
    lam = float(torch.linalg.eigvalsh((M + M.T) / 2)[0])
    z, info = model.equilibrium(xte, tol, max_iter)
    pred = model.predict_from_state(z, xte)
    zc, _ = model.equilibrium(xcal, tol, max_iter)
    pred2 = T._ridge_refit(model, zc, xcal, ycal, z, xte)
    row = {'seed': int(seed), 'lambda_min': lam, 'stable': bool(lam > 0),
           'rmse_normalized': float((pred - yte).square().mean().sqrt()),
           'rmse_raw': float(rmse_raw(pred, yte, stats)),
           'refit_rmse_normalized': float((pred2 - yte.double()).square().mean().sqrt()),
           'refit_rmse_raw': float(rmse_raw(pred2.float(), yte, stats)),
           'nonconverged': int((~info['converged']).sum())}
    model.clear_die()
    return row


def evaluate(ckpt_path, dataset=None, sigmas=(0.069, 0.116, 0.20), ks=(0, 2, 3, 4, 5, 6), n_dies=20,
             refit=(False, True), components='W,leak,U,readout,skip', trim_range=None,
             tol=1e-7, max_iter=400, threads=4, verbose=True):
    """Evaluate a checkpoint over (sigma, k). Returns a dict with one record per (sigma, k, refit).

    `dataset` is accepted for interface symmetry; the dataset in the checkpoint args is used.
    Refit False/True are computed from the same dies, so they are paired.
    """
    torch.set_num_threads(int(threads))
    L = load_checkpoint(ckpt_path)
    model, a = L['model'], L['args']
    if dataset is not None and dataset != L['dataset']:
        raise ValueError(f'checkpoint dataset is {L["dataset"]}, not {dataset}')
    d_in = L['xte'].shape[-1]; d_out = L['yte'].shape[-1]
    analog_in = L['dataset'] == 'lms_eq'
    xcal = L['xtr'][:min(CAL_SAMPLES, len(L['xtr']))]; ycal = L['ytr'][:len(xcal)]
    comps = _parse_components(components)
    base = {'checkpoint': os.path.relpath(os.path.abspath(ckpt_path), ROOT), 'dataset': L['dataset'],
            'n': model.n, 'd': d_in, 'n_out': d_out, 'readout': model.readout_mode,
            'skip': model.skip_layer is not None, 'margin': model.margin}
    records = []
    for sigma in sigmas:
        sigma = float(sigma)
        R = trim_range_for(sigma, trim_range)
        for k in ks:
            t0 = time.time()
            rows = [_die_row(model, DIE_SEED0 + i, sigma, int(k), comps, trim_range, L['xte'], L['yte'],
                             L['stats'], xcal, ycal, tol, max_iter) for i in range(int(n_dies))]
            lam = [r['lambda_min'] for r in rows]
            stable = [r for r in rows if r['stable']]
            cost = energy_cost(model, d_in, d_out, k, analog_in)
            step = 2 * R / (2 ** int(k)) if int(k) > 0 else 2 * R
            res_sig = (step / math.sqrt(12.0)) if int(k) > 0 else sigma
            for do_refit in refit:
                key = 'refit_' if do_refit else ''
                rec = dict(base)
                rec.update({'sigma': sigma, 'k': int(k), 'refit': bool(do_refit), 'n_dies': int(n_dies),
                            'trim_range_R': R if int(k) > 0 else None,
                            'residual_sigma_model': res_sig,
                            'empirical_yield': len(stable) / max(1, len(rows)),
                            'n_stable': len(stable),
                            'lambda_min_median': float(torch.tensor(lam).median()) if lam else None,
                            'lambda_min_min': min(lam) if lam else None,
                            'rmse_normalized_stable': _qstats([r[key + 'rmse_normalized'] for r in stable]),
                            'rmse_raw_stable': _qstats([r[key + 'rmse_raw'] for r in stable]),
                            'rmse_raw_all': _qstats([r[key + 'rmse_raw'] for r in rows]),
                            'nonconverged_samples': sum(r['nonconverged'] for r in rows),
                            'energy': cost,
                            'calib_bits_total': cost['calib_bits_trim'] + (cost['calib_bits_refit_per_die'] if do_refit else 0),
                            'seconds': time.time() - t0})
                records.append(rec)
            if verbose:
                rr = _qstats([r['refit_rmse_raw'] for r in stable])
                ru = _qstats([r['rmse_raw'] for r in stable])
                print(f"sigma={sigma:g} k={k} yield={len(stable)}/{len(rows)} raw(stable)={ru['mean']} "
                      f"refit_raw(stable)={rr['mean']} area={cost['area_total_um2']:.4g} "
                      f"E={cost['energy_total_J']:.4g} [{time.time()-t0:.1f}s]", flush=True)
    return {'checkpoint': base['checkpoint'], 'dataset': L['dataset'], 'n': model.n, 'd': d_in, 'n_out': d_out,
            'components': list(comps), 'n_dies': int(n_dies), 'tol': tol, 'max_iter': max_iter,
            'records': records}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', nargs='+', required=True)
    p.add_argument('--sigmas', default='0.069,0.116,0.2')
    p.add_argument('--ks', default='0,2,3,4,5,6')
    p.add_argument('--dies', type=int, default=20)
    p.add_argument('--refit', default='both', choices=['both', 'off', 'on'])
    p.add_argument('--components', default='W,leak,U,readout,skip')
    p.add_argument('--trim-range', type=float, default=None, help='fixed relative trim range R (default 3*sigma)')
    p.add_argument('--tol', type=float, default=1e-7)
    p.add_argument('--max-iter', type=int, default=400)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    sigmas = [float(s) for s in a.sigmas.split(',') if s.strip()]
    ks = [int(s) for s in a.ks.split(',') if s.strip()]
    refit = {'both': (False, True), 'off': (False,), 'on': (True,)}[a.refit]
    results = []
    for ck in a.ckpt:
        results.append(evaluate(ck, None, sigmas, ks, a.dies, refit, a.components, a.trim_range,
                                a.tol, a.max_iter, a.threads))
    out = {'trim_model': 'mid-tread k-bit trim of multiplicative factor over +-R, R=3*sigma unless fixed; '
                         'residual f/(1+c); sigma_res=step/sqrt(12)',
           'refit_bits_per_coeff': REFIT_BITS, 'refit_cal_samples': CAL_SAMPLES, 'die_seed0': DIE_SEED0,
           'results': results}
    path = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps({'wrote': path}), flush=True)
    return out


if __name__ == '__main__':
    main()
