"""Round-2 tests: fine-tuning from a checkpoint, yield-penalty warm-up and the
non-rigorous ``gauss_proxy`` yield predictor.

Covers:
  * ``--init-checkpoint``: a train.py checkpoint is loaded before training; with
    ``--learn-margin`` and a scalar-margin checkpoint the per-unit margins are
    initialised to that scalar, otherwise the load is strict;
  * ``--yield-warmup E``: the yield penalty is ramped linearly from 0 over the
    first E epochs;
  * ``gauss_proxy``: a NON-RIGOROUS calibrated Gaussian predictor of the
    eigenvalue deficit (differentiable, non-negative, and within 2x of the
    empirical 1-delta quantile of that deficit on a small random model).
"""
import json
import math

import pytest
import torch
from torch.nn import functional as F

from cmos_mondeq.model import CMOSMonDEQ
from cmos_mondeq import yield_bound as yb
from cmos_mondeq import train as T


# --------------------------------------------------------------- gauss_proxy
def _empirical_deficit(model, sigma, delta, n_dies=4000, seed0=0):
    """Empirical 1-delta quantile of lambda_min(M_nominal) - lambda_min(M_die)."""
    import numpy as np
    nom = yb.nominal_operator(model)
    lam_nom = float(torch.linalg.eigvalsh((nom + nom.T) / 2).min())
    deficits = []
    try:
        with torch.no_grad():
            for s in range(seed0, seed0 + n_dies):
                model.set_die(s, sigma, leak_sigma=sigma, components='W,leak')
                R = yb.realized_operator(model)
                lam = float(torch.linalg.eigvalsh((R + R.T) / 2).min())
                deficits.append(lam_nom - lam)
    finally:
        model.clear_die()
    return float(np.quantile(np.asarray(deficits), 1.0 - delta)), lam_nom


def test_gauss_proxy_is_accepted_and_non_negative():
    torch.manual_seed(0)
    m = CMOSMonDEQ(3, 8, 1, margin=0.1, gamma0=0.5, learn_margin=True, margin_min=0.01)
    for delta in (0.05, 0.01, 0.001):
        phi = yb.phi(m, 0.116, delta, leak_sigma=0.116, kind='gauss_proxy')
        assert torch.isfinite(phi)
        assert float(phi) >= 0.0
        slack = yb.yield_margin(m, 0.116, delta, leak_sigma=0.116, kind='gauss_proxy')
        assert torch.isfinite(slack)
        nom = yb.nominal_operator(m)
        lam_nom = torch.linalg.eigvalsh((nom + nom.T) / 2).min()
        assert torch.allclose(slack, lam_nom - phi, atol=1e-6)


def test_gauss_proxy_is_differentiable():
    torch.manual_seed(1)
    m = CMOSMonDEQ(3, 8, 1, margin=0.1, gamma0=0.5, learn_margin=True, margin_min=0.01)
    phi = yb.phi(m, 0.116, 0.01, leak_sigma=0.116, kind='gauss_proxy', smooth_tau=0.05)
    m.zero_grad(set_to_none=True)
    phi.backward()
    named = dict(m.named_parameters())
    for name in ('gamma_raw', 'a', 'margin_raw'):
        g = named[name].grad
        assert g is not None, name
        assert torch.isfinite(g).all(), name
    assert float(named['margin_raw'].grad.abs().sum()) > 0
    # the training-time penalty is finite and has a gradient too
    terms = T.yield_terms(m, sigma=0.116, delta=0.01, leak_sigma=None, kind='gauss_proxy',
                          tau=0.05, alpha=1.0, softplus_scale=0.05)
    assert terms['kind'] == 'gauss_proxy'
    assert torch.isfinite(terms['penalty'])
    m.zero_grad(set_to_none=True)
    terms['penalty'].backward()
    assert float(dict(m.named_parameters())['margin_raw'].grad.abs().sum()) > 0


def test_gauss_proxy_predicts_the_empirical_deficit():
    """The proxy is calibrated: Phi is within 2x of the empirical 1-delta
    quantile of the eigenvalue deficit on a small random model."""
    torch.manual_seed(2)
    m = CMOSMonDEQ(3, 8, 1, margin=0.1, gamma0=0.5, learn_margin=True, margin_min=0.01)
    sigma, delta = 0.116, 0.01
    phi = float(yb.phi(m, sigma, delta, leak_sigma=sigma, kind='gauss_proxy').detach())
    q, lam_nom = _empirical_deficit(m, sigma, delta)
    assert q > 0.0
    assert 0.5 * phi <= q <= 2.0 * phi, (phi, q, lam_nom)


def test_other_certificate_kinds_are_untouched():
    """Adding gauss_proxy must not change the rigorous kinds."""
    torch.manual_seed(3)
    m = CMOSMonDEQ(3, 8, 1, margin=0.1, gamma0=0.5)
    for kind in ('split', 'split2', 'bernstein', 'gaussian_taylor'):
        phi = yb.phi(m, 0.116, 0.01, leak_sigma=0.116, kind=kind)
        slack = yb.yield_margin(m, 0.116, 0.01, leak_sigma=0.116, kind=kind)
        assert torch.isfinite(phi) and torch.isfinite(slack)
    # the rigorous split2 bound is not looser than the plain split bound
    assert float(yb.phi(m, 0.116, 0.01, leak_sigma=0.116, kind='split2')) <= \
        float(yb.phi(m, 0.116, 0.01, leak_sigma=0.116, kind='split')) + 1e-9


# ----------------------------------------------------------- init checkpoint
def _make_checkpoint(path, margin=0.2, learn_margin=False, hidden=6, epochs=1):
    argv = ['--dataset', 'synthetic', '--epochs', str(epochs), '--hidden', str(hidden),
            '--batch', '256', '--threads', '1', '--seed', '0', '--margin', repr(margin),
            '--checkpoint', str(path)]
    if learn_margin:
        argv += ['--learn-margin', '--margin-min', '0.01']
    T.main(argv)
    return path


def test_init_checkpoint_expands_a_scalar_margin(tmp_path):
    """A scalar-margin checkpoint + --learn-margin -> m_i = the checkpoint margin."""
    ckpt = _make_checkpoint(tmp_path / 'ck.pt', margin=0.2, learn_margin=False)
    m = CMOSMonDEQ(2, 6, 1, margin=0.05, learn_margin=True, margin_min=0.01)
    info = T.load_init_checkpoint(m, str(ckpt), learn_margin=True, margin_min=0.01)
    assert info['mode'] == 'scalar_margin_expanded'
    assert abs(info['initial_margin'] - 0.2) < 1e-9
    mv = m.margin_vector.detach()
    assert mv.shape == (6,)
    assert torch.allclose(mv, torch.full_like(mv, 0.2), atol=1e-5)
    # the weights really came from the checkpoint
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    assert torch.allclose(m.gamma_raw.detach(), saved['model']['gamma_raw'], atol=1e-6)


def test_init_checkpoint_strict_loading(tmp_path):
    """Without --learn-margin the load is strict and must succeed or fail loudly."""
    ckpt = _make_checkpoint(tmp_path / 'ck.pt', margin=0.2, learn_margin=False)
    m = CMOSMonDEQ(2, 6, 1, margin=0.2)
    info = T.load_init_checkpoint(m, str(ckpt), learn_margin=False, margin_min=0.0)
    assert info['mode'] == 'strict'
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    assert torch.allclose(m.gamma_raw.detach(), saved['model']['gamma_raw'], atol=1e-6)
    # a model with a different width does not match -> strict load must raise
    bad = CMOSMonDEQ(2, 7, 1, margin=0.2)
    with pytest.raises(RuntimeError):
        T.load_init_checkpoint(bad, str(ckpt), learn_margin=False, margin_min=0.0)


def test_init_checkpoint_of_a_learn_margin_run_is_strict(tmp_path):
    ckpt = _make_checkpoint(tmp_path / 'ck.pt', margin=0.2, learn_margin=True)
    m = CMOSMonDEQ(2, 6, 1, margin=0.2, learn_margin=True, margin_min=0.01)
    info = T.load_init_checkpoint(m, str(ckpt), learn_margin=True, margin_min=0.01)
    assert info['mode'] == 'strict'
    assert info['checkpoint_has_margin_raw'] is True


def test_train_runs_with_init_checkpoint(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ckpt = _make_checkpoint(tmp_path / 'ck.pt', margin=0.2, learn_margin=False)
    out_json = tmp_path / 'sum.json'
    argv = ['--dataset', 'synthetic', '--epochs', '1', '--hidden', '6', '--batch', '256',
            '--threads', '1', '--seed', '0', '--learn-margin', '--margin-min', '0.01',
            '--init-checkpoint', str(ckpt), '--checkpoint', str(tmp_path / 'ck2.pt'),
            '--out-json', str(out_json)]
    T.main(argv)
    out = capsys.readouterr().out
    recs = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    heads = [r for r in recs if r.get('init_checkpoint')]
    assert len(heads) == 1
    head = heads[0]
    assert head['init_checkpoint']['mode'] == 'scalar_margin_expanded'
    assert abs(head['init_checkpoint']['initial_margin'] - 0.2) < 1e-9
    summary = [r for r in recs if 'final_evaluation' in r][-1]['final_evaluation']
    assert summary['args']['init_checkpoint'] == str(ckpt)


# -------------------------------------------------------------- yield warmup
def test_yield_warmup_ramps_lambda_linearly(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    argv = ['--dataset', 'synthetic', '--epochs', '3', '--hidden', '6', '--batch', '256',
            '--threads', '1', '--seed', '0', '--margin', '0.2', '--learn-margin',
            '--margin-min', '0.01', '--yield-kind', 'gauss_proxy', '--yield-sigma', '0.116',
            '--yield-delta', '0.01', '--yield-lambda', '0.3', '--yield-warmup', '3',
            '--checkpoint', str(tmp_path / 'ck.pt'), '--out-json', str(tmp_path / 'sum.json')]
    T.main(argv)
    out = capsys.readouterr().out
    recs = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    epochs = [r for r in recs if 'train_loss' in r]
    assert len(epochs) == 3
    effs = [r['yield_lambda_eff'] for r in epochs]
    assert effs == pytest.approx([0.1, 0.2, 0.3], rel=1e-6)
    # the penalty actually applied grows with the ramp
    pens = [r['yield_penalty'] for r in epochs]
    assert pens[0] <= pens[-1] + 1e-9
    summary = [r for r in recs if 'final_evaluation' in r][0]['final_evaluation']
    assert summary['yield_config']['warmup'] == 3


def test_yield_warmup_zero_is_the_default(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    argv = ['--dataset', 'synthetic', '--epochs', '2', '--hidden', '6', '--batch', '256',
            '--threads', '1', '--seed', '0', '--margin', '0.2', '--learn-margin',
            '--margin-min', '0.01', '--yield-kind', 'gauss_proxy', '--yield-sigma', '0.116',
            '--yield-delta', '0.01', '--yield-lambda', '0.3',
            '--checkpoint', str(tmp_path / 'ck.pt'), '--out-json', str(tmp_path / 'sum.json')]
    T.main(argv)
    out = capsys.readouterr().out
    recs = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    epochs = [r for r in recs if 'train_loss' in r]
    assert [r['yield_lambda_eff'] for r in epochs] == pytest.approx([0.3, 0.3])
    summary = [r for r in recs if 'final_evaluation' in r][0]['final_evaluation']
    assert summary['yield_config']['warmup'] == 0
    assert summary['args']['yield_warmup'] == 0
