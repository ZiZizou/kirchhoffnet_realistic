# Reusable Spectre benchmark

The tracked `scripts/spectre_bench/` tools prepare an exportable checkpoint as an HW-copies Spectre deck and compare measured waveforms with interpreter references. Output under `results/` is intentionally git-ignored; scripts, tests, and this guide are tracked. **The runner can launch real Spectre; users choose when to do that.** No Spectre or Ocean process is started by Python preparation/comparison or dry-run.

## Commands

From the repository root:

```tcsh
tcsh scripts/spectre_bench/RUN_SPECTRE_BENCH.csh notebooks/outputs/out_rung_r2/R2_seed100/phase_a_best.pt r2_seed100
```

This writes `results/spectre_bench/r2_seed100/`. Dry-run skips the simulator but computes interpreter references and reports the 1000-step interpreter stand-in:

```tcsh
setenv DRYRUN 1
tcsh scripts/spectre_bench/RUN_SPECTRE_BENCH.csh notebooks/outputs/out_rung_r2/R2_seed100/phase_a_best.pt r2_seed100
unsetenv DRYRUN
```

Run `unsetenv DRYRUN` before a real run; otherwise Spectre is skipped again.

Prepare or compare directly:

```sh
venv/bin/python scripts/spectre_bench/prepare.py --checkpoint PATH --name NAME --out-dir results/spectre_bench/NAME
venv/bin/python scripts/spectre_bench/compare.py --run-dir results/spectre_bench/NAME --dry-run
```

The reusable runner accepts `--n-specs`, `--steps-per-stage`, `--isat-max`, and `--gm-max` through `prepare.py`. `RUN_ALL_KNOWN.csh [extra-checkpoint.pt ...]` sequentially runs available R1 and R2, logs R3 as skipped (timemux unsupported), then processes extra checkpoint paths.

## Reading the output

`summary.md` gives maximum normalized state (`x`) trajectory and logit errors against the 16000-step high-resolution interpreter reference, 40-step trained-model discretization, and 1000-step interpreter. The 10% ZIG flag agreement compares observed/stand-in logits with 40-step logits using the same evaluator. Dry-run is explicitly labeled as a 1000-step interpreter stand-in, **not a Spectre measurement**. In dry-run the "vs 40-step" state error is inflated (e.g. 0.043 x for R2 versus 1.3e-2 at grid points) because the 40-step trajectory is linearly interpolated between its 41 grid points to the stand-in's sample times; a real run samples Spectre directly on the 40-step grid, so this artefact does not apply there. `*_per_spec.csv` gives each test row; `m2_compare.json` is machine-readable; `RUN.log` records timestamped stage outcomes. `refs.npz` caches reference trajectories and is keyed by absolute checkpoint path/mtime, spec count, and integration steps.

Expect around 10 minutes of Spectre time for 16 specs per checkpoint and around 8 minutes to compute the first reference cache; subsequent runs with the same cache key reuse it. CPU reference computation is limited to two torch threads.

## Supported configurations and limitations

Only exportable, non-timemux HW-copies checkpoints are accepted. The tool refuses enabled timemux configurations and the exporter must successfully build the requested model/deck. One-way edges are unsupported by the current Spectre exporter/netlist representation. A successful interpreter dry-run validates comparison plumbing, not circuit behavior. Use dry-run first and inspect outputs before asking the runner to invoke Spectre.
