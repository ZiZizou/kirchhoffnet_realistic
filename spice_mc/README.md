# GF22FDX mismatch characterization starter

`ota_mismatch.scs` is a draft Spectre MC deck using the existing spice_scope nominal setup (RVT, TT, 27 C, 0.8 V, 28 nA tail, pair at 0.4 V). **Not yet validated or run.** At inspection `spectre` was absent from PATH; previous characterize runner uses `source ~/workarea_GF22_FDX_EXT/kit.gf22fdx_ext.v1.0_4.1_stack19_oa.csh` under tcsh. Set up that environment, inspect generated `design_wrapper` to ensure the MC library is included, and run a smoke sample before trusting the MC syntax/deck.

The companion docs explain PDK observations and why numeric outputs below are analytic, not Spectre samples. PDK source is proprietary and is intentionally not copied here.
