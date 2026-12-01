"""Structural and pointwise diagnostics for CMOSMonDEQ."""
import torch


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def margin_floor(model):
    """Smallest per-unit construction margin of the model, as a float.

    Works for the scalar-margin model (where it equals ``model.margin``
    bit-for-bit) and for the per-unit learnable-margin model (where the
    certificate must hold for the worst unit, i.e. the minimum).
    """
    mv=getattr(model,'margin_vector',None)
    if mv is None: return float(model.margin)
    return float(mv.min())


def certificate(model, u=None, x=None, mismatch_samples=0, compliance_rho=0.):
    """Return structural certificate, Lipschitz and optional realized-Jacobian stats."""
    with torch.no_grad():
        W = model.matrix(); gamma = model.gamma
        M = torch.diag(gamma) - model.s_max * (W + W.T) / 2
        structural = float(torch.linalg.eigvalsh((M + M.T) / 2).min())
        # Nominal (unquantized, mismatch-free) crossbar from the model's own
        # parameterization, so low-rank/skew-factor variants are handled and the
        # -mI term is included (lead fix: the hand-rebuilt formula omitted both).
        _q, _d, _l = model.quantize_w, model._die, model._leak_die
        try:
            model.quantize_w = False
            model._die = _d.new_empty(0); model._leak_die = _l.new_empty(0)
            W_nom = model.matrix()
        finally:
            model.quantize_w, model._die, model._leak_die = _q, _d, _l
        delta = W - W_nom
        qerr = float(torch.linalg.matrix_norm(delta, 2))
        # Worst-case (smallest) per-unit construction margin; equals model.margin
        # for the scalar-margin model.
        m_floor = margin_floor(model)
        # Isolate quantization from a currently applied mismatch die.
        old_die, old_leak = model._die, model._leak_die
        try:
            model._die = torch.empty(0, device=W.device); model._leak_die = torch.empty(0, device=W.device)
            W_quantized = model.matrix()
        finally:
            model._die, model._leak_die = old_die, old_leak
        quant_delta = W_quantized - W_nom
        # Weyl perturbation bound is specifically for symmetric weight perturbation.
        sym_delta_norm = float(torch.linalg.matrix_norm((quant_delta + quant_delta.T) / 2, 2))
        result = {
            'lambda_min_certificate': structural,
            'structural_margin_realized': structural,
            'construction_margin': m_floor,
            'quantization_mismatch_weyl_lower_bound': structural - model.s_max * qerr,
            'quantization_weyl_bound': float(m_floor - model.s_max * sym_delta_norm),
            'symmetric_weight_perturbation_norm': sym_delta_norm,
            'lipschitz_upper_bound': float(model.gamma.max() + torch.linalg.matrix_norm(W, 2) * (1 + model.alpha)),
            'mismatch_yield': None,
            'compliance_rho_heuristic': float(compliance_rho),
        }
    if mismatch_samples:
        old, oldl = model._die.clone(), model._leak_die.clone(); vals = []
        seed = model._die_seed
        try:
            for i in range(mismatch_samples):
                model.set_die(i, model.mismatch_sigma, model.leak_mismatch_sigma)
                with torch.no_grad():
                    w = model.matrix(); mm = torch.diag(model.gamma) - model.s_max * (w + w.T) / 2
                    vals.append(float(torch.linalg.eigvalsh(mm).min()))
        finally:
            model._die = old; model._leak_die = oldl; model._die_seed = seed
        result['mismatch_yield'] = sum(v > 0 for v in vals) / len(vals)
        result['mismatch_margin_samples'] = vals
    if u is not None:
        if x is None: raise ValueError('actual x is required for equilibrium Jacobian diagnostics')
        vals = []
        for ui, xi in zip(u.reshape(-1, model.n), x.reshape(-1, x.shape[-1])):
            ji = torch.autograd.functional.jacobian(lambda q: model.field(q[None, :], xi[None, :])[0], ui.detach(), vectorize=True)
            vals.append(float(torch.linalg.eigvalsh(-(ji + ji.T) / 2).min()))
        ordered = sorted(vals)
        med = ordered[len(vals)//2] if len(vals) % 2 else (ordered[len(vals)//2-1] + ordered[len(vals)//2]) / 2
        result.update({
            'u_space_lambda_min_neg_symJ_per_sample': vals,
            'u_space_lambda_min_neg_symJ_min': min(vals),
            'u_space_lambda_min_neg_symJ_median': med,
            'u_space_lambda_min_neg_symJ_fraction_negative': sum(v < 0 for v in vals) / len(vals),
            'u_space_lambda_min_neg_symJ_mean': sum(vals) / len(vals),
        })
    if model.output_compliance:
        result['compliance_z_certificate_fraction'] = None if u is None else sum(v >= margin_floor(model)-1e-6 for v in result['u_space_lambda_min_neg_symJ_per_sample']) / len(vals)
    return result
