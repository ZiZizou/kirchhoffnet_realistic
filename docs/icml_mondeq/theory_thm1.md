# Theorem 1: split diagonal/off-diagonal yield certificate

Let $M=\operatorname{diag}(\gamma)-s\operatorname{sym}(W)$, $s=s_{\max}$, and
$\widetilde M=\operatorname{diag}(\gamma_i e^{\sigma_\ell\eta_i})-s\operatorname{sym}(W\odot e^{\sigma\xi})$ with independent standard normal coordinates (no mean correction). Define the unconditional mean
\[
\bar M=\operatorname{diag}(\gamma_i e^{\sigma_\ell^2/2})-s e^{\sigma^2/2}\operatorname{sym}(W).
\]
Write $\widetilde M-\bar M=D+O$, with $D$ diagonal and $O$ symmetric, zero-diagonal. In particular
\[
D_{ii}=\gamma_i(e^{\sigma_\ell\eta_i}-e^{\sigma_\ell^2/2})-sW_{ii}(e^{\sigma\xi_{ii}}-e^{\sigma^2/2}).
\]
For $d_1+d_2=\delta$, let $a_{d_1}$ satisfy $\sum_i\Pr(D_{ii}<-a_{d_1})\le d_1$. Each probability is bounded by partitioning $\eta\in[-8,8]$ into 2,000 cells. Since $\gamma_i>0$, the conditional tail probability in $\xi_{ii}$ is nonincreasing in $\eta$ for either sign of $W_{ii}$ (also when $W_{ii}=0$); evaluate it at the left endpoint of each cell, multiply by the exact Gaussian cell mass, and add $2\Phi(-8)$. A relative outward safety factor is applied. Bisection and a small grid over $d_1$ determine the threshold. The differentiable training path remains a Gaussian-linearized surrogate, not the reported certificate.

For the off-diagonal part, truncate only the $n(n-1)$ directed Gaussian coordinates at
\[
T_o=\sqrt{2\log(4n(n-1)/d_2)}.
\]
Let $m_o=E[e^{\sigma Z}\mid |Z|\le T_o]$, $v_o=\operatorname{Var}(e^{\sigma Z}\mid |Z|\le T_o)$, and $b_o=\max_{|z|\le T_o}|e^{\sigma z}-m_o|$. For $O$ centered at its conditional truncated mean, its variance parameter and increment bound are
\[
v_o^*=\max_i\frac{s^2v_o}{4}\sum_{j\ne i}(W_{ij}^2+W_{ji}^2),\qquad
L_o=\frac{s b_o}{2}\max_{i\ne j}|W_{ij}|.
\]
With $q=\log(2n/d_2)$, set $t_o=L_oq/3+\sqrt{2v_o^*q+(L_oq/3)^2}$. Add the deterministic centering correction $c_o=s|m_o-e^{\sigma^2/2}|\|\operatorname{offdiag}(\operatorname{sym}W)\|_2$ (bounded by the implementation's matrix norm). One-sided matrix Bernstein gives a valid candidate bound. A second candidate uses $O=\sigma G+R$: Tropp's one-sided Gaussian-series inequality gives $\Pr(\lambda_{\max}(-\sigma G)>\sqrt{2v_g\log(4n/d_2)})\le d_2/2$, where $v_g=(s\sigma/2)^2\max_i\sum_{j\ne i}(W_{ij}^2+W_{ji}^2)$. On the same truncation event, Taylor's theorem bounds the remainder by Schur row sums of $s|W|r$, with $r=\max_{|z|\le T_o}|e^{\sigma z}-1-\sigma z|+|e^{\sigma^2/2}-1|$. The cutoff failure costs at most $d_2/2$. Both candidates include the same deterministic center correction $c_o$; taking their minimum is valid because each is a bound at the same failure level.

## Theorem
Define $\Phi_{\rm split}=a_{d_1}+\min(t_o^{\rm Bernstein},t_o^{\rm Gaussian}+r_o)+c_o$. If
\[
\boxed{\lambda_{\min}(\bar M)-\Phi_{\rm split}>0,}
\]
then $\Pr(\lambda_{\min}(\widetilde M)>0)\ge1-\delta$.

**Proof.** Weyl's inequality yields $\lambda_{\min}(\widetilde M)\ge\lambda_{\min}(\bar M)+\min_iD_{ii}-\lambda_{\max}(-O)$. The union bound controls the diagonal event by $d_1$. For the off-diagonal event, the coordinate truncation failure is at most $d_2/2$ and the one-sided $n$-dimensional matrix-Bernstein tail is at most $d_2/2$. A union bound over these events proves the claim. The diagonal variables require no truncation. The `split` evaluation certificate uses the numerical integral; `smooth_tau>0` activates a Gaussian-linearized differentiable diagonal surrogate for training only, not a reported certificate.

## Interpretation and comparisons

Leak/self-coupling cancellation makes $M_{ii}=\gamma_i-sW_{ii}$ comparatively small even when $|\gamma_i|$ and $|W_{ii}|$ are individually large. The split certificate explicitly accounts for these high-leverage magnitudes in the exact diagonal tail instead of letting them dominate a global Bernstein increment bound. This is the mechanism a yield-certified training objective can exploit.

`bernstein` remains a rigorous comparison, but its uniform increment term includes large diagonal summands. `gaussian_taylor` is the earlier rigorous linearization/remainder comparison. `worstcase_spectral` and `worstcase_frobenius` are pathwise mismatch bounds under Gaussian truncation. `proxy` and `bvh` remain unverified tightness heuristics. The verification sweep reports empirical versus predicted quantiles and empirical yield; Monte Carlo is a diagnostic and does not replace the theorem.

## Verification summary (5,000 dies/setting)

| Family | Settings | Median split / empirical diagonal+off-diagonal deficit | Split certificates | Certified-but-inconsistent |
|---|---:|---:|---:|---:|
| Random | 96 | 2.00 | 0 | 0 |
| Low-leak | 72 | 4.52 | 4 | 0 |
| Checkpoints | 32 | 3.71 | 0 | 0 |

The low-leak family sets $\gamma_i\approx m+10^{-3}$ and uses near-zero self-coupling. The table summarizes total split ratios; diagonal and off-diagonal empirical deficits are recorded separately in the JSON diagnostics. Consistency is checked against the empirical-yield sampling tolerance.
