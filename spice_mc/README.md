# GF22FDX mismatch characterization starter

`ota_mismatch.scs` is a partially validated Spectre MC deck using the spice_scope nominal setup (RVT, TT, 27 C, 0.8 V, 28 nA tail, pair at 0.4 V). Spectre 23.1 completed 200/200 mismatch iterations with the `tt_localmc_post` wrapper section and `variations=mismatch`, seed 71823. Run from this directory with `tcsh ./run_mc.csh` after sourcing the kit under tcsh. This only validates basic simulator execution: mirror-output samples, gm/Isat/offset extraction, area sweep, and mismatch-disabled control are not implemented, so do not treat it as a finished characterization.

The companion docs explain PDK observations and why numeric outputs below are analytic, not Spectre samples. PDK source is proprietary and is intentionally not copied here.


## Layout-practice sweeps (validated 2026-11-30)

Run `layout_nf.scs`, `layout_length.scs`, `layout_pair.scs`, `layout_acv.scs`, and `layout_nominal.scs` with the same `tcsh` kit setup described above. `layout_extract.py` reports sample σ/mean from the raw per-iteration files and interpolates the pair's current-crossing offset. The mismatch decks each use 200 local mismatch runs, 28 nA, 27 C, RVT, 0.8 V, and the wrapper's default switches; raw directories/logs are ignored. Results and the model-guide interpretation are appended to `docs/icml_mondeq/mismatch_realism.md`. Schematic NF sweeps approximate device fingers but do not encode an actual interdigitated/common-centroid placement or matched centroid distance; use physical-layout extraction for final sign-off.
