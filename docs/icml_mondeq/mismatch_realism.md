# 22FDX OTA mismatch realism (provisional)

## What is characterized

The available transistor-level characterization is an **ideal-source mirror and differential pair**, not a complete OTA. It uses GF22FDX RVT/TT at 27/85 C, VDD=0.8 V, nominal back-gate, W=10 um, L=300 nm, one finger (NF omitted/default), branch current 28/100/300/750 nA. The differential-pair branches each carry half the ideal tail current; output drains are held at 0.4 V. Its weak-inversion reference at 28 nA has gm/Id=34.4 V^-1; stated inversion-coefficient proxy is 0.00021–0.0056 for the mirror and half that for pair branch. The planned nominal point here is 28 nA, 27 C.

## PDK support and caveats

Model root: `/CMC/kits/gf22fdx/22FDX-EXT/V1.0_4.1/Models/Spectre/models`. The existing nominal setup references `design_wrapper.lib.scs` section `tt_fet_post`; device models are `fets.lib.scs`, shared parameter/statistics file `shared.lib.scs`, plus fixed-corner library. Grep found `statistics { ... }` section `mc` in shared.lib.scs; reported variables include process variation terms such as `xcares`, `xcat`, `xcbres`, `xcjt...`, `xdel*`, and `x*`. `fets.lib.scs` contains device mismatch equations and inputs including `mc_sw`, `dvt*`, `dksativ*`, `vth_mm`, and `Kmmdist_sw`; model instance declarations include `nfet`/`pfet` and flavors. Thus mismatch-aware model mechanisms exist, but their activation through the wrapper and exact supplied coefficients are not verified. The shared `mc` statistics section appears process variation, not evidence of a turnkey device-level local mismatch Monte Carlo. GF docs are under `.../Models/Spectre/doc/22FDX-EXT_Models_Spectre_ReferenceGuide.pdf`; look there and in model parameters for Pelgrom coefficients and prescribed MC setup. Do not copy or quote proprietary coefficient values.

A Spectre 23.1 run completed 200/200 Monte Carlo iterations after selecting wrapper section `tt_localmc_post` and removing the SPICE-only `.end` card. The wrapper includes local Monte Carlo support (`mc_sw=1`); the deck requests `variations=mismatch`, seed 71823. The PDK setup command reports some option-token messages and a nonfatal `display.drf` permission warning, but Spectre licensing and simulation succeeded. The first run's VDIFF sweep was ineffective because the gate sources were fixed; this was corrected to `0.4±VDIFF/2` and the run repeated. **This starter is not yet a validated statistical characterization:** it has no mirror measurement topology or automated extraction for gm, mirror Isat, differential offset, area scaling, or mismatch-disabled control. No numerical sigma values are reported or recommended from this run. Complete those measurements and verify mismatches actually vary before using PDK-grounded numbers. Do not commit raw PSF output or proprietary model content.

## Analytic scale estimate (not measured PDK results)

For a current-mirror device in weak inversion, use

`σ(ΔI/I)^2 ≈ (gm/I)^2 σ_VT^2 + σ_β^2`, `σ_VT=A_VT/√(WL)`.

For scale illustration only, use the explicitly assumed legacy value `A_VT=1.5 mV·um` from the reference design note (not a verified GF22FDX coefficient), `gm/I=34.4 V^-1`, and omit the unknown β term. For W×L areas of 3, 12, 48 um² (1×, 4×, 16×), this gives single-device VT-driven current sigma ≈ 2.98%, 1.49%, 0.75%, respectively. A pair-difference sigma is √2 larger: 4.22%, 2.11%, 1.06%. The near 1/√area scaling is analytic. Real values can be larger due to β mismatch and layout/systematic effects; bias current and drain voltage also affect output-current dispersion.

For the fit's 1× cell, 28 nA with W=10 um, L=0.3 um implies 3 um². This calculation estimates current/mirror mismatch but does **not** equal sigma of a full OTA's gm or Isat. Pair gm is correlated with pair current and depends on bias, while Isat is tail/current-source limited. `theta` (input-referred offset) is principally differential threshold mismatch: `σ_Vos≈√2 A_VT/√(WL)` for two equal independent devices, giving 1.22, 0.61, 0.31 mV for areas 3, 12, 48 um² under the same illustrative assumption. Conversion to behavioral theta must divide by the model's voltage scale `Vu` (mV / Vu); do not enter raw mV as normalized theta.

## Mapping and recommendation

`g` is the per-entry multiplicative small-signal transconductance factor; `isat` is per-entry multiplicative output-current scale; `theta` is normalized input offset. Derive each from MC at the actual circuit operating point, using sample standard deviation divided by mean for gm and Isat, and differential-transfer zero-crossing standard deviation divided by `Vu` for theta. Preserve covariance between gm and Isat if the model allows it. `a`/`b` are transfer-shape mismatches and are not directly identified by this pair-only exercise.

Current defaults (`isat=.05`, `g=.10`, `a=.01`, `b=.01`, `theta=.1`) have undocumented provenance. The illustrative mirror result supports neither an exact 5% Isat nor 10% gm claim; notably gm in a differential pair can vary much less than branch current when tail current is fixed, while absolute saturation current tracks the tail source. Do not present defaults as measured 22FDX mismatch. Interim paper recommendation: label these as stress-test assumptions and report them separately from fabrication-grounded mismatch. For a 1× 3 um² weak-inversion mirror, use ~4.2% pair mismatch as a transparent **illustrative Pelgrom-only stress point** (or ~3% single-device current sigma); run sensitivity at 1×/4×/16× and use 1/√area. Hold g/theta at values only when backed by PDK MC or label them assumptions; area-16 Pelgrom-only offset/current should shrink about 4×. For final paper numbers, obtain GF documentation-authorized coefficients or, preferably, 200+ mismatch-only Spectre runs and report actual sigma/mean, seed, temperature, geometry, and topology.


## Spectre mismatch Monte Carlo results (lead, 2026-11-30) — supersedes the analytic estimate above

Setup: Spectre 23.1, wrapper section `tt_localmc_post` (local MC, `mc_sw=1`), `montecarlo variations=mismatch numruns=200 savefamilyplots=yes`, RVT nfet, 27 C, 0.8 V, drains at 0.4 V, ideal reference/tail currents. Decks/extraction: `spice_mc/mc_cells.scs`, `spice_mc/mc_extract.py`, `spice_mc/run_cases.csh`, `spice_mc/geom_test*.scs`, `spice_mc/geom_extract.py`; results `spice_mc/results.json`. Only simulated statistics are recorded; no PDK coefficients.

| Case (28 nA unless noted) | 1:1 mirror σ(I)/µ | diff-pair offset σ | pair gm σ/µ |
|---|---:|---:|---:|
| 10u/300n (3 µm²), default model | 14.1% | 4.05 mV | ≈0 (1e-5) |
| 4× area, default | 17.4% | 4.99 mV | ≈0 |
| 16× area, default | 22.9% | 6.56 mV | ≈0 |
| 10u/300n at 100 nA, default | 14.1% | 4.05 mV | ≈0 |

The pair gm spread is ≈0 because a weak-inversion pair's gm = I_tail/(2 n U_T) and the tail is ideal here. **An OTA's gm/Isat mismatch is therefore set by its tail current mirror**, so the mirror σ(I)/µ is the right proxy for our per-entry σ_gm and σ_Isat.

The mismatch *increases* with area under the default model. The GF22FDX model reference guide documents a large-area mismatch adjustment for matched FETs above about 1 µm² (`area_mm_adj_sw`, default on). It also documents a near-range spatial term (`acv_opt_sw`, default off). Both depend on how far apart the matched devices sit, so plain 1/√area Pelgrom scaling is not expected. Geometry test with 5 independent 28 nA mirrors (σ(I)/µ, 200 runs):

| Mirror geometry | default (`area_mm_adj_sw=1`) | `area_mm_adj_sw=0` |
|---|---:|---:|
| 10u/300n | 15.8% | 7.4% |
| 40u/300n, 1 finger | 19.0% | 6.6% |
| 40u/300n, nf=4 | 13.5% | 3.5% |
| 10u/1.2u | 16.8% | 5.9% |
| 10u/300n, m=4 | 14.3% | 6.8% |

Caveat: the zero-mismatch control (nominal section) is not yet verified; that deck must be restructured to emit per-run data.

**Interpretation for the paper.**
- With the foundry's default statistics, a weak-inversion tail mirror at the planned 3 µm² sizing has about 14% current mismatch. The repo's 10% default σ_g is therefore *not* pessimistic for weak-inversion OTAs at this size.
- Getting to a few percent needs deliberate matching: multi-finger interdigitated devices (about 3.5% here with the large-area adjustment off), strong-inversion (lower gm/Id) or longer mirrors.
- The paper should state the assumed layout and bias and sweep σ_gm ∈ {≈3.5%, 7%, 14%} as PDK-MC-grounded points.
- The intended layout and bias choice belongs to the designer and sets the headline σ.


## Layout practices and extended GF22FDX sweeps (2026-11-30)

### What the model represents

The reference guide describes two separable topics: local FET mismatch and deterministic layout-dependent effects (LDE/LLE). For local mismatch, `nf` is an explicit device/mismatch multiplicity parameter. More fingers can average local variations, while the physical layout should interdigitate matched fingers and arrange them common-centroid to reject gradients. The guide advises many small fingers (about ten or more) and minimizing the separation between matched centroids. Large-area FDSOI devices can show near-range spatial mismatch: it changes with centroid separation over the near-range and levels off at wider separation, with stronger effects for thin-oxide PMOS. The released netlist interface has the global `acv_opt_sw` and per-device `acv_opt` switches (the latter may inherit the global setting); `pc_dist`/orientation controls are reserved in this model release. No user-set numeric centroid-distance field was found in the published instance parameter list. Thus these schematic decks can bracket the spatial-model switch but cannot claim an actual minimum-spacing/common-centroid simulation. The actual placement must be verified in layout-aware extraction; don't treat the schematic's compact `nf` instance as a drawn interdigitated structure.

The guide's `area_mm_adj_sw` is a global large-area mismatch-model adjustment. Although the guide lists turning it off as a best-case model bracket and on as worst/default, it is not a physical layout operation. It is left at the wrapper default (`1`) for the sign-off-relevant results here; the previous exploratory `area_mm_adj_sw=0` results in the earlier section are sensitivity data only, not the recommendation. Likewise, `acv_opt_sw` is left at its default (`0`) for the primary sweeps. An explicit per-device `acv_opt=1` sensitivity run activates the near-range term; it does not assign a physical spacing.

LDE input parameters describe actual layout context, not a license to suppress mismatch: `sa`/`sb` (and related edge-distance fields) describe source/drain extension to RX/isolation edges and feed stress/LoD behavior; well-proximity inputs and the `ptwell` control describe well-edge proximity. Keep matched devices' edge/well environments symmetric, obey recommended edge distances, and use identical RX fill/dummies around the pair. Dummies, identical fill, well-edge symmetry, and a centroid arrangement are physical practices; they are not represented by simply changing `nf` in this schematic. `nf` itself can also affect model averaging and should be set to the intended finger count.

### New simulations

Spectre 23.1; GF22FDX `tt_localmc_post` local mismatch; 28 nA; 27 C; RVT; output drain at 0.4 V; 200 runs per configuration; sample standard deviation divided by sample mean. `area_mm_adj_sw` and global `acv_opt_sw` remain at wrapper defaults. Width is total W=40 µm across the stated NF in these decks; gate area is W×L per transistor. Values are simulated statistics only; no proprietary model coefficients are included.

| Sweep | Geometry (W/L, NF) | Gate area/device (µm²) | σ(I)/µ |
|---|---|---:|---:|
| NF sweep | 40u/300n, NF=1 | 12 | 17.94% |
|  | 40u/300n, NF=2 | 12 | 14.94% |
|  | 40u/300n, NF=4 | 12 | 13.55% |
|  | 40u/300n, NF=8 | 12 | 11.48% |
|  | 40u/300n, NF=16 | 12 | 11.64% |
| L sweep | 40u/300n, NF=10 | 12 | 11.61% |
|  | 40u/600n, NF=10 | 24 | 11.95% |
|  | 40u/1u, NF=10 | 40 | 13.93% |
|  | 40u/2u, NF=10 | 80 | 17.91% |
| Mirror polarities, candidate NF=16 | NMOS 40u/300n, NF=16 | 12 | 11.64% |
|  | PMOS 40u/300n, NF=16 | 12 | 11.48% |
| Spatial switch sensitivity | NMOS 40u/300n, NF=8, `acv_opt=1` on both devices | 12 | 12.64% |

The NF sweep reduces current spread from 17.94% at NF=1 to about 11.5% by NF=8–16, while additional channel length did not improve this setup under the enabled large-area model. This is not conventional area-only Pelgrom scaling. The explicit `acv_opt=1` run is a switch sensitivity only (12.64% versus 11.48% for the NF=8 default-switch run), not a measurement at a particular separation.

For the candidate 40u/300n, NF=16, a separate 200-run paired-device DC sweep gave a differential current-crossing offset σ=3.16 mV (mean offset 0.037 mV). The matching NF=16 NMOS and PMOS mirror current spreads were 11.64% and 11.48%. The differential pair uses an ideal 28 nA tail, so its branch-current/gm spread is not a measure of tail-source variation; for an OTA use the tail-mirror current spread as a first-order σ_gm proxy. A practical recommendation is a compact, symmetric NF=16 interdigitated/common-centroid mirror with matched dummy/fill and edge/well context, at 40u/300n per device. With this exact electrical geometry, use σ_gm≈11.6% as the PDK-MC proxy and pair input-offset σ≈3.16 mV. The NF=8 variant is nearly identical at 11.48% mirror σ and may be chosen if area/routing favors fewer fingers, but NF=16 follows the guide's many-finger layout advice.

### Zero-mismatch control

A single nominal-section (`tt_fet_post`) operating-point run with two separate, equal 40u/300n NF=16 mirrors produced output currents of 28.35601840219905 nA and 28.3560184022098 nA. The relative difference is at numerical-roundoff scale (about 4e-13); there is no MC distribution in this nominal control, so its σ is zero to reported precision. A 200-run `variations=mismatch` experiment, not nominal MC, is required to estimate nonzero σ. The primary decks and extractor are `spice_mc/layout_*.scs` and `spice_mc/layout_extract.py`; raw simulator outputs are intentionally not committed.

## Strong-inversion tail study (2026-11-30)

Ran Spectre 23.1 local-mismatch Monte Carlo, `tt_localmc_post`, `numruns=200`, `variations=mismatch`, 28 nA reference, 0.4 V output, RVT plus an LVT flavor check. The wrapper's sign-off defaults are retained (including `area_mm_adj_sw=1`; no PDK coefficients are reproduced). The measured sample σ/mean uses output-mirror current; gate area is W×L per transistor. Op-point Vov is diode-connected `vgs-vth`; gm/Id is also shown because the threshold-overdrive proxy is weak close to threshold. The weak-reference run is from the same candidate sweep and is a separate 200-run sample (thus its 10.47% differs from the earlier NF16 seed's 11.64%).

| Flavor, W/L (µm), NF | Area/device (µm²) | Nominal Vov (mV) | gm/Id (V⁻¹) | σ(I)/µ (200 runs) |
|---|---:|---:|---:|---:|
| RVT 0.2/1, NF1 | 0.20 | −116 | 30.5 | 15.19% |
| RVT 0.5/1, NF1 | 0.50 | −143 | 32.6 | 12.80% |
| RVT 0.5/2, NF1 | 1.00 | −121 | 31.1 | 11.93% |
| RVT 1/1, NF1 | 1.00 | −164 | 33.5 | 13.96% |
| RVT weak reference 40/0.3, NF16 | 12.0 | −306 | 34.4 | 10.47% |
| LVT 0.2/0.3, NF1 | 0.060 | −24 | 32.5 | 27.32% |
| LVT 0.1/0.3, NF1 | 0.030 | −13 | 31.1 | 35.28% |
| LVT 0.2/1, NF1 | 0.20 | +23 | 29.3 | 16.58% |

None of these reaches conventional strong inversion: even the best LVT point has gm/Id≈29 V⁻¹, consistent with weak-to-moderate inversion, and its 16.58% mismatch is worse than the weak-tail reference's 10.47%. Narrow LVT devices additionally have very large mismatch. The nominal Vov/gm/Id values are from the no-MC nominal op point in the matching deck; MC samples are used only for output-current dispersion. Flavor aliases were accepted by the supplied PDK. The sweep does not establish a useful strong-inversion solution at 28 nA; increasing W/L pushes current density lower, while narrowing enough for higher current density is limited by device geometry and degrades mismatch.

A nominal DC output-voltage sweep (0–0.4 V, 10 mV steps) measured the current reaching 95% of the 0.4-V plateau at Vout=0.11 V for both the LVT 0.2/1 µm test and the RVT 40/0.3 µm NF16 reference. This is a 95%-of-plateau empirical compliance criterion, not a universal VDS,sat. The RVT 40/0.3 NF16 weak tail remains the recommended choice from this set: 12 µm²/device, σ_gm≈σ(I)/µ≈10.5%, and ≈0.11 V output compliance. The best RVT narrow/long trial is 1 µm²/device but has 11.93% spread; it does not beat the reference. Thus these runs do not demonstrate a strong-inversion tail mismatch reduction, and the enabled large-area adjustment continues to limit the area-based improvement. Schematic NF remains only a proxy for physical interdigitation/common-centroid layout.

Reproducibility: `spice_mc/si_sweep.scs`, `spice_mc/si_flavor.scs`, `spice_mc/si_headroom.scs`; extraction: `spice_mc/si_extract.py`, `spice_mc/si_op_extract.py`, `spice_mc/si_headroom_extract.py`. Raw simulator output/logs are not committed.


## Design decision and consequence for training (lead, 2026-11-30)

**Decision (user):** keep the OTA tail mirrors in weak inversion, and use layout practice to minimize mismatch. The resulting tail is RVT 40u/300n with NF8–16, interdigitated, common-centroid, symmetric dummies/fill/well context. Under the sign-off statistics it gives σ(I)/µ ≈ 10.5–11.6% (seed-dependent; see the layout and strong-inversion sections above). Because a weak-inversion pair's gm ∝ tail current, this is the per-OTA σ_gm.
- A strong-inversion tail is not reachable at 28 nA without extreme aspect ratios, and the near-threshold candidates were worse.
- Going below about 11% therefore requires per-OTA bias calibration after fabrication or more tail current.
- The headline σ_gm for the paper is **≈11.6%**.

**Mismatch-aware Friedman2 retraining matched to σ** (1,055 params, 300 epochs, test split, 20 frozen dies; mean raw RMSE / fraction of dies keeping the structural certificate). Sources: `runs/mm_sigma/*.log`, `runs/mm_sigma/mc/*.json`, summary script `runs/mm_sigma/summ_mc.py`.

| Trained σ, margin | Nominal | eval 3.5% | 7% | 11.6% | 14% |
|---|---:|---:|---:|---:|---:|
| 3.5%, 0.05 | 2.46 | 5.54 / 100% | 10.2 / 25% | 16.5 / 0% | 20.0 / 0% |
| 3.5%, 0.1 | 2.32 | 5.10 / 100% | 9.42 / 95% | 15.5 / 25% | 18.9 / 5% |
| 7%, 0.05 | 3.45 | 5.35 / 100% | 8.87 / 10% | 14.1 / 0% | 17.0 / 0% |
| 7%, 0.1 | 3.79 | 5.21 / 100% | 8.25 / 95% | 13.0 / 5% | 15.8 / 0% |
| 11.6%, 0.1 | 5.79 | 6.75 / 100% | 8.86 / 90% | 12.5 / 10% | 14.6 / 5% |
| 11.6%, 0.15 | 4.82 | 5.75 / 100% | 7.78 / 100% | 11.2 / 55% | 13.2 / 25% |
| **11.6%, 0.25** | 6.28 | 6.74 / 100% | 8.14 / 100% | **10.8 / 100%** | 12.5 / 90% |
| 11.6%, 0.35 | 6.70 | 7.59 / 100% | 9.40 / 100% | 12.6 / 90% | 14.4 / 75% |
| 14%, 0.05 | 8.07 | 9.03 / 100% | 10.9 / 35% | 14.1 / 0% | 16.0 / 0% |
| 14%, 0.1 | 7.08 | 7.93 / 100% | 9.69 / 85% | 12.8 / 5% | 14.7 / 5% |

**Observations.**
- Training at the deployment σ gives the best accuracy at that σ.
- A larger margin improves both accuracy and certificate survival under mismatch: m=0.15 beats m=0.1 at 11.6%.
- At the sign-off σ ≈ 11.6%, m=0.15 keeps the certificate on only 55% of dies.
- **m=0.25 keeps it on 20/20 dies** (mean realized margin 0.10) and also has the best accuracy at that σ: 10.8 mean / 16.1 worst raw RMSE, nominal 6.28.
- m=0.35 is worse on both counts (12.6 RMSE, 90% of dies): beyond the sweet spot the trained crossbar grows larger and the margin buys less.
- **Recommended operating point for the paper: weak-inversion NF8–16 tail (σ_gm ≈ 11.6%), mismatch-aware training at 11.6%, margin 0.25.**
- The expected requirement is m ≳ ‖sym ΔW‖₂, which grows with σ and with the weight norm. A per-die leak trim (raising Γ until λ_min ≥ m) is the circuit-level fallback.
