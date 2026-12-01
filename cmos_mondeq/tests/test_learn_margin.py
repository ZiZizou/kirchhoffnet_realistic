"""Tests for per-unit learnable margins (Algorithm 1 selective margin allocation).

Covers:
  * scalar mode is bit-identical to the historical behaviour;
  * the learnable parameterisation (m_i = margin_min + softplus(raw_i)) and its
    gradients (through the crossbar, the forward pass and the yield penalty);
  * the certified operator equals diag(m) + a^T a in both modes.
"""
import json
import math

import pytest
import torch
from torch.nn import functional as F

from cmos_mondeq.model import CMOSMonDEQ
from cmos_mondeq.certificate import certificate, margin_floor
from cmos_mondeq import yield_bound as yb
from cmos_mondeq import train as T


def _reference_matrix(model):
    """The historical (scalar-margin) matrix formula, recomputed by hand."""
    g = F.softplus(model.gamma_raw) + 1e-5
    skew = model.s - model.s.T
    return (torch.diag(g - model.margin) - model.a.T @ model.a + skew) / model.s_max


def test_scalar_mode_matrix_is_bit_identical():
    torch.manual_seed(0)
    m = CMOSMonDEQ(3, 6, margin=0.2)
    assert m.learn_margin is False
    assert torch.equal(m.matrix(), _reference_matrix(m))
    # margin_vector is the constant scalar margin, exactly.
    mv = m.margin_vector
    assert mv.shape == (6,)
    assert float(mv.min()) == float(mv.max()) == m.margin
    assert margin_floor(m) == m.margin


def test_scalar_mode_certificate_outputs_unchanged():
    torch.manual_seed(1)
    m = CMOSMonDEQ(2, 5, margin=0.13)
    c = certificate(m)
    assert c['construction_margin'] == m.margin
    # the Weyl bound uses the scalar margin
    assert c['quantization_weyl_bound'] == float(m.margin - m.s_max * c['symmetric_weight_perturbation_norm'])
    assert margin_floor(m) == m.margin


def test_learn_margin_initialisation_and_bounds():
    torch.manual_seed(2)
    m = CMOSMonDEQ(2, 8, margin=0.2, learn_margin=True, margin_min=0.01)
    assert m.learn_margin is True
    assert 'margin_raw' in dict(m.named_parameters())
    mv = m.margin_vector
    assert mv.shape == (8,)
    # initialised at the requested margin ...
    assert torch.allclose(mv, torch.full_like(mv, 0.2), atol=1e-6)
    # ... and floored by margin_min
    assert float(mv.min()) >= 0.01


def test_learn_margin_respects_margin_min_under_optimisation():
    torch.manual_seed(3)
    m = CMOSMonDEQ(2, 4, margin=0.2, learn_margin=True, margin_min=0.05)
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        loss = m.margin_vector.sum()  # push the margins down
        loss.backward()
        opt.step()
    assert float(m.margin_vector.min()) >= 0.05 - 1e-6


def test_learn_margin_gradients_flow():
    torch.manual_seed(4)
    m = CMOSMonDEQ(2, 5, margin=0.15, learn_margin=True, margin_min=0.01)
    # (a) through the crossbar matrix
    m.matrix().sum().backward()
    g = dict(m.named_parameters())['margin_raw'].grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0
    # (b) through the equilibrium forward pass
    m.zero_grad(set_to_none=True)
    x = torch.randn(6, 2)
    y = m(x, grad='ift-dense', tol=1e-6, max_iter=50)
    y.square().sum().backward()
    g = dict(m.named_parameters())['margin_raw'].grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0


def test_yield_penalty_gradient_reaches_the_margin():
    """With a scalar margin the yield regulariser has almost no leverage; with a
    per-unit margin it must push on ``margin_raw``."""
    torch.manual_seed(5)
    m = CMOSMonDEQ(2, 6, margin=0.1, learn_margin=True, margin_min=0.01)
    terms = T.yield_terms(m, sigma=0.116, delta=0.01, leak_sigma=None, kind='split',
                          tau=0.05, alpha=1.0, softplus_scale=0.05)
    terms['penalty'].backward()
    g = dict(m.named_parameters())['margin_raw'].grad
    assert g is not None and torch.isfinite(g).all()
    assert float(g.abs().sum()) > 0


def test_certified_operator_is_diag_margin_plus_ata():
    for learn in (False, True):
        torch.manual_seed(6)
        m = CMOSMonDEQ(2, 6, margin=0.2, learn_margin=learn, margin_min=0.01 if learn else 0.0)
        M = yb.nominal_operator(m)
        expected = torch.diag(m.margin_vector.to(M.dtype)) + m.a.T @ m.a
        assert torch.allclose(M, expected, atol=1e-6), (learn, M, expected)
        # the eigenvalues match too
        lam = torch.linalg.eigvalsh((M + M.T) / 2)
        lam_ref = torch.linalg.eigvalsh((expected + expected.T) / 2)
        assert torch.allclose(lam, lam_ref, atol=1e-6)


def test_learn_margin_matrix_uses_the_per_unit_margins():
    torch.manual_seed(7)
    m = CMOSMonDEQ(2, 4, margin=0.2, learn_margin=True, margin_min=0.01)
    with torch.no_grad():
        m.margin_raw.add_(torch.tensor([0.5, -0.5, 0.25, 0.0]))
    mv = m.margin_vector.detach()
    g = F.softplus(m.gamma_raw) + 1e-5
    skew = m.s - m.s.T
    expected = (torch.diag(g - mv) - m.a.T @ m.a + skew) / m.s_max
    assert torch.allclose(m.matrix(), expected, atol=1e-6)
    assert not torch.allclose(mv, torch.full_like(mv, 0.2))


def test_train_runs_with_learn_margin_flags(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ckpt = tmp_path / 'ck.pt'
    argv = ['--dataset', 'synthetic', '--epochs', '2', '--hidden', '6', '--batch', '256',
            '--threads', '1', '--seed', '0', '--margin', '0.2', '--learn-margin',
            '--margin-min', '0.01', '--margin-l1', '0.01', '--checkpoint', str(ckpt),
            '--out-json', str(tmp_path / 'sum.json')]
    T.main(argv)
    out = capsys.readouterr().out
    recs = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    epochs = [r for r in recs if 'train_loss' in r]
    assert len(epochs) == 2
    for rec in epochs:
        for key in ('margin_mean', 'margin_min', 'margin_max'):
            assert key in rec
        assert rec['margin_min'] >= 0.01 - 1e-6
    summary = [r for r in recs if 'final_evaluation' in r][0]['final_evaluation']
    assert 'margin_allocation' in summary
    alloc = summary['margin_allocation']
    assert alloc['min'] >= 0.01 - 1e-6
    assert alloc['min'] <= alloc['mean'] <= alloc['max']
    assert len(alloc['per_unit']) == 6
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    cfg = saved['model_config']
    assert cfg['learn_margin'] is True and cfg['margin_min'] == 0.01
    assert 'margin_raw' in saved['model']


def test_margin_l1_pushes_the_margin_down(tmp_path, monkeypatch):
    """--margin-l1 expresses "margin costs accuracy/bandwidth": with it the
    learned margins must end up smaller than without it."""
    monkeypatch.chdir(tmp_path)
    means = {}
    for l1 in ('0.0', '1.0'):
        argv = ['--dataset', 'synthetic', '--epochs', '3', '--hidden', '6', '--batch', '256',
                '--threads', '1', '--seed', '0', '--margin', '0.4', '--learn-margin',
                '--margin-min', '0.01', '--margin-l1', l1,
                '--checkpoint', str(tmp_path / f'ck{l1}.pt'),
                '--out-json', str(tmp_path / f'sum{l1}.json')]
        T.main(argv)
        means[l1] = json.loads((tmp_path / f'sum{l1}.json').read_text())['margin_allocation']['mean']
    assert means['1.0'] < means['0.0']


@pytest.mark.parametrize('margin', [0.05, 0.2, 0.5])
def test_margin_min_floor_is_respected_for_any_init(margin):
    torch.manual_seed(8)
    m = CMOSMonDEQ(2, 3, margin=margin, learn_margin=True, margin_min=0.01)
    mv = m.margin_vector
    assert float(mv.min()) >= 0.01 - 1e-6
    assert torch.allclose(mv, torch.full_like(mv, margin), atol=1e-5)
