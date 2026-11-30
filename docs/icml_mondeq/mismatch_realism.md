# 22FDX OTA mismatch realism (provisional)

## What is characterized

The available transistor-level characterization is an **ideal-source mirror and differential pair**, not a complete OTA. It uses GF22FDX RVT/TT at 27/85 C, VDD=0.8 V, nominal back-gate, W=10 um, L=300 nm, one finger (NF omitted/default), branch current 28/100/300/750 nA. The differential-pair branches each carry half the ideal tail current; output drains are held at 0.4 V. Its weak-inversion reference at 28 nA has gm/Id=34.4 V^-1; stated inversion-coefficient proxy is 0.00021–0.0056 for the mirror and half that for pair branch. The planned nominal point here is 28 nA, 27 C.

## PDK support and caveats

Model root: `/CMC/kits/gf22fdx/22FDX-EXT/V1.0_4.1/Models/Spectre/models`. The existing nominal setup references `design_wrapper.lib.scs` section `tt_fet_post`; device models are `fets.lib.scs`, shared parameter/statistics file `shared.lib.scs`, plus fixed-corner library. Grep found `statistics { ... }` section `mc` in shared.lib.scs; reported variables include process variation terms such as `xcares`, `xcat`, `xcbres`, `xcjt...`, `xdel*`, and `x*`. `fets.lib.scs` contains device mismatch equations and inputs including `mc_sw`, `dvt*`, `dksativ*`, `vth_mm`, and `Kmmdist_sw`; model instance declarations include `nfet`/`pfet` and flavors. Thus mismatch-aware model mechanisms exist, but their activation through the wrapper and exact supplied coefficients are not verified. The shared `mc` statistics section appears process variation, not evidence of a turnkey device-level local mismatch Monte Carlo. GF docs are under `.../Models/Spectre/doc/22FDX-EXT_Models_Spectre_ReferenceGuide.pdf`; look there and in model parameters for Pelgrom coefficients and prescribed MC setup. Do not copy or quote proprietary coefficient values.

No MC was run. `spectre` was not on PATH in the remote shell at inspection. The deck at `spice_mc/ota_mismatch.scs` is a starting point only: verify actual model-wrapper inclusion, mismatch activation/variation setting, simulator syntax, and extracted results before reporting it as an MC run. In particular, sweep variable definition and `nfet` device availability in the wrapper must be smoke-tested. The 200-run target could not be timed.

## Analytic scale estimate (not measured PDK results)

For a current-mirror device in weak inversion, use

`σ(ΔI/I)^2 ≈ (gm/I)^2 σ_VT^2 + σ_β^2`, `σ_VT=A_VT/√(WL)`.

For scale illustration only, use the explicitly assumed legacy value `A_VT=1.5 mV·um` from the reference design note (not a verified GF22FDX coefficient), `gm/I=34.4 V^-1`, and omit the unknown β term. For W×L areas of 3, 12, 48 um² (1×, 4×, 16×), this gives single-device VT-driven current sigma ≈ 2.98%, 1.49%, 0.75%, respectively. A pair-difference sigma is √2 larger: 4.22%, 2.11%, 1.06%. The near 1/√area scaling is analytic. Real values can be larger due to β mismatch and layout/systematic effects; bias current and drain voltage also affect output-current dispersion.

For the fit's 1× cell, 28 nA with W=10 um, L=0.3 um implies 3 um². This calculation estimates current/mirror mismatch but does **not** equal sigma of a full OTA's gm or Isat. Pair gm is correlated with pair current and depends on bias, while Isat is tail/current-source limited. `theta` (input-referred offset) is principally differential threshold mismatch: `σ_Vos≈√2 A_VT/√(WL)` for two equal independent devices, giving 1.22, 0.61, 0.31 mV for areas 3, 12, 48 um² under the same illustrative assumption. Conversion to behavioral theta must divide by the model's voltage scale `Vu` (mV / Vu); do not enter raw mV as normalized theta.

## Mapping and recommendation

`g` is the per-entry multiplicative small-signal transconductance factor; `isat` is per-entry multiplicative output-current scale; `theta` is normalized input offset. Derive each from MC at the actual circuit operating point, using sample standard deviation divided by mean for gm and Isat, and differential-transfer zero-crossing standard deviation divided by `Vu` for theta. Preserve covariance between gm and Isat if the model allows it. `a`/`b` are transfer-shape mismatches and are not directly identified by this pair-only exercise.

Current defaults (`isat=.05`, `g=.10`, `a=.01`, `b=.01`, `theta=.1`) have undocumented provenance. The illustrative mirror result supports neither an exact 5% Isat nor 10% gm claim; notably gm in a differential pair can vary much less than branch current when tail current is fixed, while absolute saturation current tracks the tail source. Do not present defaults as measured 22FDX mismatch. Interim paper recommendation: label these as stress-test assumptions and report them separately from fabrication-grounded mismatch. For a 1× 3 um² weak-inversion mirror, use ~4.2% pair mismatch as a transparent **illustrative Pelgrom-only stress point** (or ~3% single-device current sigma); run sensitivity at 1×/4×/16× and use 1/√area. Hold g/theta at values only when backed by PDK MC or label them assumptions; area-16 Pelgrom-only offset/current should shrink about 4×. For final paper numbers, obtain GF documentation-authorized coefficients or, preferably, 200+ mismatch-only Spectre runs and report actual sigma/mean, seed, temperature, geometry, and topology.
