"""Differentiable die-yield bounds for the FIELD operator of CMOSMonDEQ.

The field operator is M_F = diag(gamma) - sym(W), where W=model.matrix().
"""
import math
import torch


def _nominal(model):
    q, d, l = model.quantize_w, model._die, model._leak_die
    try:
        model.quantize_w = False
        model._die = torch.empty(0, device=model.gamma_raw.device)
        model._leak_die = torch.empty(0, device=model.gamma_raw.device)
        return model.matrix(), torch.nn.functional.softplus(model.gamma_raw) + 1e-5
    finally:
        model.quantize_w, model._die, model._leak_die = q, d, l


def nominal_operator(model):
    w, g = _nominal(model)
    return torch.diag(g) - model.s_max * (w + w.T) / 2


def realized_operator(model):
    """Return M_F=diag(gamma_tilde)-s*sym(W_tilde) for the active die."""
    w = model.matrix()
    return torch.diag(model.gamma) - model.s_max * (w + w.T) / 2


def variance_profile(model, sigma, leak_sigma=None):
    """Untruncated linearized entry variances, for legacy Gaussian-Taylor bound."""
    w, g = _nominal(model)
    s = float(sigma); sl = s if leak_sigma is None else float(leak_sigma)
    v = (s * model.s_max / 2) ** 2 * (w.square() + w.T.square())
    diag = (sl * g).square() + (s * model.s_max * torch.diagonal(w)).square()
    return v - torch.diag(torch.diagonal(v)) + torch.diag(diag)


def _smoothmax(x, tau):
    return tau * torch.logsumexp(x.reshape(-1) / tau, dim=0) if tau and tau > 0 else x.max()


def truncation_threshold(n, delta):
    """One common cutoff ensuring P(any of n^2+n normals exceeds T)<=delta/2."""
    return math.sqrt(2 * math.log(4 * (n*n+n) / delta))


def _trunc_lognormal(a, T, ref):
    """Conditional mean and variance of exp(a Z) given |Z|<=T, exact CDF formulas."""
    tt = torch.as_tensor(T, dtype=ref.dtype, device=ref.device)
    aa = torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
    p = torch.special.ndtr(tt) - torch.special.ndtr(-tt)
    def moment(k):
        return torch.exp(0.5 * (k*aa).square()) * (
            torch.special.ndtr(tt-k*aa) - torch.special.ndtr(-tt-k*aa)) / p
    mu = moment(1)
    var = (moment(2) - mu.square()).clamp_min(0.)
    # max |X-mu| over truncated interval; monotonicity makes endpoints sufficient.
    xmax = torch.exp(aa * tt)
    xmin = torch.exp(-aa * tt)
    bound = torch.maximum((xmax-mu).abs(), (xmin-mu).abs())
    return mu, var, bound


def _bernstein_components(model, sigma, delta, leak_sigma=None, smooth_tau=None):
    w, g = _nominal(model); n = model.n; s = float(sigma)
    sl = s if leak_sigma is None else float(leak_sigma)
    T = truncation_threshold(n, delta)
    mw, vw, bw = _trunc_lognormal(s, T, w)
    ml, vl, bl = _trunc_lognormal(sl, T, g)
    # Exact conditional mean operator; draws remain mutually independent under E.
    centered_mean = torch.diag(g*ml) - model.s_max * (w*mw + (w*mw).T) / 2
    base = nominal_operator(model)
    # For Z= Mtilde - conditional mean, variance matrix sum E[Y_k^2] is diagonal.
    coeff = model.s_max / 2
    vmat = (coeff**2) * vw * (w.square() + w.T.square())
    diag_extra = (model.s_max * torch.diagonal(w)).square() * vw + g.square()*vl
    vmat = vmat - torch.diag(torch.diagonal(vmat)) + torch.diag(diag_extra)
    vparam = _smoothmax(vmat.sum(1), smooth_tau)
    # Each scalar entry produces a symmetric two-coordinate summand; its norm is
    # |coefficient|*max|X-mu|. Diagonal W and leak summands have the analogous bound.
    wmax = _smoothmax(w.abs(), smooth_tau)
    dmax = _smoothmax(torch.diagonal(w).abs(), smooth_tau)
    gmax = _smoothmax(g.abs(), smooth_tau)
    L = _smoothmax(torch.stack([coeff*wmax*bw, model.s_max*dmax*bw, gmax*bl]), smooth_tau)
    q = math.log(4*n/delta)  # Bernstein tail allocated delta/2 after truncation.
    t = L*q/3 + torch.sqrt((2*vparam*q + (L*q/3).square()).clamp_min(0))
    eig_mean = torch.linalg.eigvalsh((centered_mean+centered_mean.T)/2).min()
    eig_base = torch.linalg.eigvalsh((base+base.T)/2).min()
    bias = (eig_base-eig_mean).clamp_min(0)
    return t, bias, centered_mean, T, vparam, L


def _split_components(model, sigma, delta, leak_sigma=None, smooth_tau=None):
    """Split diagonal exact tail plus truncated off-diagonal Bernstein.

    The diagonal quantile is computed from the exact two-lognormal law via
    one-dimensional Gaussian integration; this path is evaluation-only.
    """
    import scipy.special
    import numpy as np
    w,g=_nominal(model); n=model.n; s=float(sigma)
    sl=s if leak_sigma is None else float(leak_sigma)
    # Grid-search failure-budget allocations; each tail is union bounded.
    best=None
    for frac in (.1,.2,.35,.5,.65,.8,.9):
        d1=delta*frac; d2=delta-d1
        means_w=math.exp(s*s/2); means_l=math.exp(sl*sl/2)
        K=8.0; N=2000
        edges=np.linspace(-K,K,N+1)
        cell_mass=scipy.special.ndtr(edges[1:])-scipy.special.ndtr(edges[:-1])
        eta_lo=edges[:-1]
        def cdf_deficit(i,a):
            A=float(g[i].detach()); B=float((model.s_max*w[i,i]).detach())
            x=A*(np.exp(sl*eta_lo)-means_l)
            if B == 0:
                p=(x < -a).astype(float)
            else:
                threshold=means_w+(x+a)/B
                if s == 0:
                    p=(means_w > threshold).astype(float) if B>0 else (means_w < threshold).astype(float)
                elif B>0:
                    p=np.where(threshold<=0,1.,scipy.special.ndtr(-np.log(np.maximum(threshold,1e-300))/s))
                else:
                    p=np.where(threshold<=0,0.,scipy.special.ndtr(np.log(np.maximum(threshold,1e-300))/s))
            # For gamma>=0, the conditional probability decreases with eta for either sign of B.
            return min(1.,float(np.dot(p,cell_mass)) + 2*scipy.special.ndtr(-K))*(1+1e-9)
        if smooth_tau and smooth_tau > 0:
            # Differentiable Gaussian-linearized surrogate for training only;
            # evaluation certificates use the exact integral above.
            z=float(scipy.special.ndtri(1-d1/n))
            sd=torch.sqrt((sl*g).square()+(s*model.s_max*torch.diagonal(w)).square()+1e-30)
            adiag=float(z)*_smoothmax(sd,smooth_tau)
        else:
            lo,hi=0.,max(1.,float((g.abs().max()+model.s_max*w.diagonal().abs().max()).detach())*math.expm1(8*max(s,sl)+1))
            for _ in range(55):
                mid=(lo+hi)/2
                if sum(cdf_deficit(i,mid) for i in range(n)) > d1: lo=mid
                else: hi=mid
            adiag=hi
        To=math.sqrt(2*math.log(4*max(1,n*(n-1))/d2))
        mw,vw,bw=_trunc_lognormal(s,To,w)
        _,vl,bl=_trunc_lognormal(sl,To,g)
        off=w-torch.diag(torch.diagonal(w))
        coeff=model.s_max/2
        # Variance parameter for off-diagonal summands only.
        vo=(coeff**2)*vw*(off.square()+off.T.square())
        vpar=_smoothmax(vo.sum(1),smooth_tau)
        L=coeff*bw*_smoothmax(off.abs(),smooth_tau)
        q=math.log(2*n/d2)
        toff=L*q/3+torch.sqrt((2*vpar*q+(L*q/3).square()).clamp_min(0))
        # Independent Gaussian-series alternative: allocate d2/2 to truncation
        # and d2/2 to Tropp's one-sided Gaussian tail.
        vgauss=(coeff*s)**2*(off.square()+off.T.square()).sum(1).max()
        qg=math.log(4*n/d2)
        gauss=torch.sqrt(2*vgauss*qg)
        rem=max(abs(math.expm1(s*To)-s*To),abs(math.expm1(-s*To)+s*To))+abs(math.expm1(s*s/2))
        schur=(model.s_max*rem*off.abs().sum(1).max())
        toff=torch.minimum(toff,gauss+schur)
        # Center correction from conditional truncated off-diagonal mean to true mean.
        center_bias=model.s_max*torch.linalg.matrix_norm(torch.diag(torch.diagonal(w*0))+((mw-means_w)*(off+off.T)/2),2)
        total=adiag+float(toff.detach()+center_bias.detach())
        if best is None or total<best[0]: best=(total,adiag,toff,center_bias,d1,d2)
    total,adiag,toff,center_bias,d1,d2=best
    mean=torch.diag(g*math.exp(sl*sl/2))-model.s_max*math.exp(s*s/2)*(w+w.T)/2
    return torch.as_tensor(adiag,dtype=w.dtype,device=w.device)+toff+center_bias, mean, (adiag,toff,d1,d2)


def _certified_rho(sigma, T, P=40, cells=20000):
    """Conservative central-moment radius for truncated lognormal."""
    import numpy as np
    from scipy.special import ndtr
    s=float(sigma); z=2*ndtr(T)-1
    def raw(k): return math.exp(.5*(k*s)**2)*(ndtr(T-k*s)-ndtr(-T-k*s))/z
    m=raw(1); var=raw(2)-m*m
    edges=np.linspace(-T,T,cells+1); a=edges[:-1]; b=edges[1:]
    y0=np.exp(s*a); y1=np.exp(s*b)
    dmax=np.maximum(abs(y0-m),abs(y1-m)); dmin=np.minimum(abs(y0-m),abs(y1-m))
    crossing=(a<=math.log(m)/s)&(b>=math.log(m)/s) if s else np.zeros_like(a,dtype=bool)
    dmin[crossing]=0.
    near=np.where((a<=0)&(b>=0),0.,np.minimum(abs(a),abs(b)))
    far=np.maximum(abs(a),abs(b))
    ph=np.exp(-.5*near**2)/math.sqrt(2*math.pi)
    pl=np.exp(-.5*far**2)/math.sqrt(2*math.pi)
    widths=b-a; ups=[]; los=[]
    for p in range(3,P+1):
        ups.append(float(np.sum(widths*dmax**p*ph)/z)*(1+1e-9))
        los.append(float(np.sum(widths*dmin**p*pl)/z))
    bound=max(abs(math.exp(s*T)-m),abs(math.exp(-s*T)-m))
    rs=[(2*u/(math.factorial(p)*var))**(1/(p-2)) for p,u in zip(range(3,P+1),ups)]
    rs.append((2*bound*ups[-1]/(math.factorial(P+1)*var))**(1/(P-1)))
    rs.append(bound/(P+2))
    return max(rs)*(1+1e-9),bound,var,ups,los


def _gauss_proxy_components(model, sigma, delta, leak_sigma=None, smooth_tau=None):
    """NON-RIGOROUS calibrated Gaussian predictor of the eigenvalue deficit.

    This is **not** a certificate and must never be reported as one.  It is a
    cheap, differentiable surrogate for the size of the mismatch perturbation,
    built from the Gaussian (linearised) picture of the log-normal mismatch
    model:

        Phi = z * max_i sqrt(sigma_l^2 gamma_i^2 + sigma^2 (s_max W_ii)^2)
              + 2 * nu_off,
        nu_off = sigma * max_i sqrt( sum_{j != i} s_max^2 (W_ij^2 + W_ji^2) / 4 ),

    where ``z = Phi_N^{-1}(1 - delta/(2n))`` is the union-bound quantile over the
    ``n`` diagonal coordinates and ``2 nu_off`` is the semicircle-law spectral
    edge of the off-diagonal perturbation.  The quantity is a *predictor* of the
    deficit ``lambda_min(M_nominal) - lambda_min(M_die)`` (and hence of the
    smallest safe margin), calibrated against the empirical 1-delta quantile of
    that deficit; it is **not** a rigorous upper bound on it.
    """
    w, g = _nominal(model)
    n = model.n
    s = float(sigma)
    sl = s if leak_sigma is None else float(leak_sigma)
    # z = Phi_N^{-1}(1 - delta/(2n)) = sqrt(2) * erfinv(1 - delta/n)
    z = math.sqrt(2.0) * torch.erfinv(
        torch.as_tensor(1.0 - delta / n, dtype=w.dtype, device=w.device))
    diag_sd = torch.sqrt((sl * g).square() +
                         (s * model.s_max * torch.diagonal(w)).square() + 1e-30)
    amax = _smoothmax(diag_sd, smooth_tau)
    off = w - torch.diag(torch.diagonal(w))
    row_var = ((s * model.s_max / 2) ** 2) * (off.square() + off.T.square()).sum(dim=1)
    nu = torch.sqrt(row_var.clamp_min(0.0) + 1e-30)
    nu_off = _smoothmax(nu, smooth_tau)
    return z * amax + 2.0 * nu_off


def _split2_components(model, sigma, delta, leak_sigma=None, smooth_tau=None):
    """Split certificate with an additional bounded-moment Bernstein candidate.

    For Y=e^(sigma Z) conditioned on |Z|<=T, let b=max|Y-EY| and v=Var(Y).
    Since |Y-EY|<=b, E|Y-EY|^p<=b^(p-2)v. Thus R=b/3
    satisfies (p!/2)R^(p-2)>=b^(p-2) for every integer p>=3 (equality
    holds at p=3; the inequality follows inductively since p+1>=3). For an off-diagonal
    symmetric atom H=Eij+Eji, H^(2k)=P and H^(2k+1)=H, where
    P=Eii+Ejj and -P<=H<=P; hence the matrix moment condition follows.
    """
    w,g=_nominal(model); n=model.n; s=float(sigma)
    base,mean,parts=_split_components(model,sigma,delta,leak_sigma,smooth_tau)
    adiag,toff,d1,d2=parts
    To=math.sqrt(2*math.log(4*max(1,n*(n-1))/d2))
    _,vw,bw=_trunc_lognormal(s,To,w)
    rho,b_scalar,variance_scalar,moment_upper,moment_lower=_certified_rho(s,To)
    off=w-torch.diag(torch.diagonal(w)); coeff=model.s_max/2
    vo=(coeff**2)*vw*(off.square()+off.T.square())
    vpar=_smoothmax(vo.sum(1),smooth_tau)
    R=coeff*rho*_smoothmax(off.abs(),smooth_tau)
    q=math.log(2*n/d2)
    mom=R*q+torch.sqrt((2*vpar*q+(R*q).square()).clamp_min(0))
    tighter=torch.minimum(toff,mom)
    result=base-toff+tighter
    return result,mean,(adiag,tighter,d1,d2,mom)


def phi(model, sigma, delta, leak_sigma=None, kind='split', smooth_tau=None):
    """Nominal-margin perturbation threshold; split is the certified default.

    gaussian_taylor and bernstein are rigorous comparison bounds. bvh is
    an unverified sharp-scaling proxy and is not a certificate. proxy is likewise
    non-rigorous and intended only for tightness plots.  gauss_proxy is a
    NON-RIGOROUS calibrated Gaussian *predictor* of the eigenvalue deficit
    (see ``_gauss_proxy_components``): it is useful as a differentiable
    training objective and as a calibrated predictor of the required margin,
    but it is NOT a certificate and its slack must not be read as one.
    """
    if not 0 < delta < 1: raise ValueError('delta must be in (0,1)')
    allowed = {'split','split2','bernstein','gaussian_taylor','bvh','proxy','worstcase_spectral','worstcase_frobenius','gauss_proxy'}
    if kind not in allowed: raise ValueError('unknown kind')
    w,g=_nominal(model); s=float(sigma); sl=s if leak_sigma is None else float(leak_sigma); n=model.n
    T=truncation_threshold(n,delta)
    if kind=='gauss_proxy':
        # non-rigorous calibrated predictor (never a certificate)
        return _gauss_proxy_components(model,s,delta,sl,smooth_tau)
    if kind.startswith('worstcase'):
        ew=math.expm1(s*T); el=math.expm1(sl*T)
        if kind=='worstcase_spectral':
            # Entrywise relative perturbations are controlled by || |W| ||_2.
            return model.s_max*ew*torch.linalg.matrix_norm(w.abs(),2)+el*g.abs().max()
        return model.s_max*ew*torch.linalg.matrix_norm(w,'fro')+el*g.norm()
    if kind in {'split','split2'}:
        component_fn=_split_components if kind=='split' else _split2_components
        bound,mean,_=component_fn(model,s,delta,sl,smooth_tau)
        nominal=nominal_operator(model)
        eigmean=torch.linalg.eigvalsh((mean+mean.T)/2).min()
        eignom=torch.linalg.eigvalsh((nominal+nominal.T)/2).min()
        return bound+(eignom-eigmean).clamp_min(0.)
    if kind=='bernstein':
        t,bias,*_ = _bernstein_components(model,s,delta,sl,smooth_tau)
        return t+bias
    if kind in {'proxy','bvh'}:
        # Sharp leading-order heuristic for the centered truncated entries.
        _,_,_,_,vparam,L = _bernstein_components(model,s,delta,sl,smooth_tau)
        sharp = 2*torch.sqrt(vparam) + L*math.sqrt(2*math.log(2*n))
        if kind=='proxy': return sharp
        # BVH's Theorem 1.1 is verified for Gaussian symmetric independent entries;
        # centered truncated-lognormal entries differ, so expose only as explicitly
        # unverified proxy (never use for a yield certificate).
        eps=.05
        return (1+eps)*(2*torch.sqrt(vparam)+6/math.sqrt(math.log1p(eps))*L*math.sqrt(math.log(n)))
    # Previous Gaussian linearization plus a truncation/Taylor Schur remainder.
    v=variance_profile(model,s,sl); nu2=_smoothmax(v.sum(1),smooth_tau)
    linear=torch.sqrt((2*nu2*math.log(4*n/delta)).clamp_min(0))
    def rem(a): return 0.5*(a*T)**2*math.exp(a*T)+abs(math.exp(a*a/2)-1)
    rw=rem(s); rl=rem(sl)
    remainder=((model.s_max/2)*(w.abs()+w.T.abs())*rw + torch.diag(g.abs()*rl)).abs().sum(1).max()
    shifted=torch.diag(g*math.exp(sl*sl/2))-model.s_max*math.exp(s*s/2)*(w+w.T)/2
    shift=torch.linalg.matrix_norm(shifted-nominal_operator(model),2)
    return linear+remainder+shift


def yield_margin(model, sigma, delta, leak_sigma=None, kind='split', smooth_tau=None):
    """Certified lower margin for split, Bernstein, and Gaussian-Taylor kinds.

    For ``gauss_proxy`` the returned value is the *predicted* slack
    ``lambda_min(M_nominal) - Phi_gauss_proxy``; it is a calibrated predictor,
    NOT a certificate.
    """
    s=float(sigma); sl=s if leak_sigma is None else float(leak_sigma)
    w,g=_nominal(model)
    if kind=='gauss_proxy':
        bound=_gauss_proxy_components(model,s,delta,sl,smooth_tau)
        nom=nominal_operator(model)
        return torch.linalg.eigvalsh((nom+nom.T)/2).min()-bound
    if kind in {'split','split2'}:
        component_fn=_split_components if kind=='split' else _split2_components
        bound,mean,_=component_fn(model,s,delta,sl,smooth_tau)
        return torch.linalg.eigvalsh((mean+mean.T)/2).min()-bound
    if kind=='bernstein':
        t,_,center,*_=_bernstein_components(model,s,delta,sl,smooth_tau)
        return torch.linalg.eigvalsh((center+center.T)/2).min()-t
    shifted=torch.diag(g*math.exp(sl*sl/2))-model.s_max*math.exp(s*s/2)*(w+w.T)/2
    return torch.linalg.eigvalsh((shifted+shifted.T)/2).min()-phi(model,s,delta,sl,kind,smooth_tau)


def empirical_yield(model, sigma, n_dies, leak_sigma=None, seed0=0):
    oldd,oldl,oldseed=model._die.clone(),model._leak_die.clone(),model._die_seed
    vals=[]
    try:
        with torch.no_grad():
            for seed in range(seed0,seed0+n_dies):
                model.set_die(seed,sigma,leak_sigma,components='W,leak')
                vals.append(torch.linalg.eigvalsh(realized_operator(model)).min())
    finally:
        model._die,model._leak_die,model._die_seed=oldd,oldl,oldseed
    x=torch.stack(vals)
    return {'yield':float((x>0).float().mean()),'lambda_min':x}
