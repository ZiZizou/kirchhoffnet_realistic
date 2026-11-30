# GF22FDX mismatch characterization starter

`ota_mismatch.scs` is a partially validated Spectre MC deck using the spice_scope nominal setup (RVT, TT, 27 C, 0.8 V, 28 nA tail, pair at 0.4 V). Spectre 23.1 completed 200/200 mismatch iterations with the `tt_localmc_post` wrapper section and `variations=mismatch`, seed 71823. Run from this directory with `tcsh ./run_mc.csh` after sourcing the kit under tcsh. This only validates basic simulator execution: mirror-output samples, gm/Isat/offset extraction, area sweep, and mismatch-disabled control are not implemented, so do not treat it as a finished characterization.

The companion docs explain PDK observations and why numeric outputs below are analytic, not Spectre samples. PDK source is proprietary and is intentionally not copied here.
