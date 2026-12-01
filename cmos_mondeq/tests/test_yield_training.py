"""Tests for Algorithm 1 (differentiable yield-certified training) and the new benchmarks."""
import json, math, os
import pytest
import torch
from torch.nn import functional as F

from cmos_mondeq.model import CMOSMonDEQ
from cmos_mondeq import train as T


def _synthetic(seed):
    """Reproduce the synthetic fallback data of cmos_mondeq.train.load_data."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(2048, 2, generator=g)
    y = (torch.sin(3 * x[:, 0]) + 0.5 * torch.cos(4 * x[:, 1]))[:, None]
    return x[:1600], y[:1600]


def test_default_run_matches_direct_huber_loss(tmp_path, monkeypatch, capsys):
    """With the yield flags off the training loss is exactly the plain Huber loss."""
    monkeypatch.chdir(tmp_path)
    argv = ['--dataset', 'synthetic', '--epochs', '1', '--hidden', '4', '--batch', '256',
            '--threads', '1', '--seed', '0', '--checkpoint', str(tmp_path / 'ck.pt')]
    T.main(argv)
    out = capsys.readouterr().out
    recs = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    rec = [r for r in recs if 'train_loss' in r][0]
    assert 'yield_margin' not in rec and 'yield_penalty' not in rec

    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = CMOSMonDEQ(2, 4, 1, margin=.1, gamma0=.5, alpha=.01, input_scale=1., low_rank=None,
                       readout='u', skip=False, quantize_w=False, mismatch_sigma=0.,
                       output_compliance=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt = _synthetic(0)
    model.train()
    order = torch.randperm(len(xt))
    losses = []
    for ids in order.split(256):
        opt.zero_grad(set_to_none=True)
        pred, _ = model(xt[ids], True, grad='ift-dense', tol=1e-6, max_iter=200)
        loss = F.huber_loss(pred, yt[ids], delta=1.)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert abs(rec['train_loss'] - sum(losses) / len(losses)) < 1e-9


def test_yield_penalty_is_finite_differentiable_and_improves_the_margin():
    """The regulariser is finite, has gradients on gamma_raw/a/s and raises the margin."""
    torch.manual_seed(0)
    model = CMOSMonDEQ(2, 4, 1, margin=0.0, gamma0=0.05)
    kwargs = dict(sigma=0.116, delta=0.01, leak_sigma=None, kind='bernstein', tau=0.05,
                  alpha=1.0, softplus_scale=0.05)
    terms = T.yield_terms(model, **kwargs)
    assert torch.isfinite(terms['penalty']) and float(terms['penalty']) > 0
    assert torch.isfinite(terms['margin']) and float(terms['margin']) < 0
    model.zero_grad(set_to_none=True)
    terms['penalty'].backward()
    named = dict(model.named_parameters())
    for name in ('gamma_raw', 'a', 's'):
        g = named[name].grad
        assert g is not None, name
        assert torch.isfinite(g).all(), name
    assert float(named['gamma_raw'].grad.abs().sum()) > 0

    before = float(T.yield_terms(model, **kwargs)['margin'])
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = T.yield_terms(model, **kwargs)['penalty']
        loss.backward()
        opt.step()
    after = float(T.yield_terms(model, **kwargs)['margin'])
    assert after > before + 1e-6, (before, after)


@pytest.mark.parametrize('dataset', ['lms_eq', 'lasso', 'heat1d'])
def test_new_benchmarks_run_one_epoch(dataset, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    argv = ['--dataset', dataset, '--epochs', '1', '--hidden', '8', '--batch', '128',
            '--threads', '1', '--seed', '0', '--max-train', '256',
            '--checkpoint', str(tmp_path / 'ck.pt')]
    T.main(argv)
    out = capsys.readouterr().out
    recs = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    assert recs[0]['dataset_fallback'] is False, 'frozen benchmark was not loaded'
    summary = [r for r in recs if 'final_evaluation' in r][0]['final_evaluation']
    assert math.isfinite(summary['test_rmse_normalized'])
    assert summary['test_rmse_normalized'] > 0
    curve = summary['training_curve']
    assert len(curve) == 1 and math.isfinite(curve[0]['train_loss'])
    if dataset == 'heat1d':
        assert math.isfinite(summary['test_ood_rmse_normalized'])
    else:
        assert 'test_ood_rmse_normalized' not in summary


def test_evaluation_flags_report_die_statistics(tmp_path, monkeypatch, capsys):
    """--eval-dies produces per-sigma yield / certificate / RMSE statistics."""
    monkeypatch.chdir(tmp_path)
    out_json = tmp_path / 'summary.json'
    argv = ['--dataset', 'synthetic', '--epochs', '1', '--hidden', '6', '--batch', '256',
            '--threads', '1', '--seed', '0', '--max-train', '256', '--eval-dies', '8',
            '--eval-rmse-dies', '2', '--eval-sigmas', '0.116', '--eval-readout-refit',
            '--out-json', str(out_json), '--checkpoint', str(tmp_path / 'ck.pt')]
    T.main(argv)
    saved = json.loads(out_json.read_text())
    de = saved['die_evaluation']
    assert '0.116' in de
    entry = de['0.116']
    assert entry['n_dies'] == 8
    assert 0.0 <= entry['empirical_yield'] <= 1.0
    assert entry['lambda_min_median'] is not None
    assert set(entry['certified']) == {'delta_0.05', 'delta_0.01', 'delta_0.001'}
    for c in entry['certified'].values():
        assert c['certified'] in (True, False)
    assert entry['rmse_dies_evaluated'] == 2
    assert entry['refit_rmse_normalized_all']['n'] == 2
