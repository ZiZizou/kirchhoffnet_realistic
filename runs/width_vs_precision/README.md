# Width vs precision: trim-model evaluation (Claim 2)

Claim under test: an untrimmed wide disordered monDEQ with a per-die linear
readout refit matches or beats a narrower monDEQ whose OTAs are individually
trimmed with k-bit trim DACs, at equal power and area.

Files:
- `eval_trim.py`: trim model, die evaluation, energy accounting. Importable and CLI.
- `plot.py`: RMSE vs area, energy and calibration bits, one panel per sigma.
- `out/`: sanity-run JSON and logs.

## Trim model

Each OTA-backed multiplicative factor is `f = exp(sigma * xi)` (components W, leak, U,
readout, skip, as drawn by `CMOSMonDEQ.set_die`). `trimmed_die` draws the raw die
through `set_die` with the same seed, so raw mismatch is identical with and
without trim. It then replaces each die buffer with a trimmed one.

For a k-bit trim over the relative range +-R (default R = 3 sigma):

- `e = f - 1`, `step = 2R / 2^k`
- trim code `c = clip(step * round(e / step), -R, R)`; codes beyond +-R saturate
- residual factor `f_res = f / (1 + c)`, so `f_res - 1 ~ e - c` to first order
- residual is uniform on one step, `sigma_res = step / sqrt(12)`, which is the §8 law
- k = 0 returns the raw factor unchanged

Choice of model: §8 of `docs/icml_mondeq/why_mismatch_hurts.md` used
`sigma_res = (2R/2^k)/sqrt(12)`, with R = 3 sigma = 35%. That is the
quantization-error model, and this code uses the same one. The multiplicative
form `f/(1+c)` is used rather than the additive `f - c` because the die factors
multiply the weights and the trim DAC is a current or gain scale.

Known gap: the §8 numbers were measured with a nominal-trained model at sigma
11.6%. Here R = 3 sigma is applied per sigma, so the trim range scales with
the sigma being swept. Pass `--trim-range` to fix R instead.

## Energy and area accounting

`energy_cost` calls `runs/power/energy_model.end_to_end(n, d, n_out, trim_bits=k,
analog_in=(dataset=='lms_eq'), margin=model.margin)`. It reports:

- `area_total_um2`, including trim area (`trim.area_total_um2`)
- `energy_total_J`, including the trim static power times the inference period
- `calib_bits_trim = n_ota * k`
- `calib_bits_refit_per_die = (n+1)*n_out (+ d*n_out if skip) * 8`

The refit bit width of 8 is an assumption (`REFIT_BITS`). Calibration bits in the
JSON are `calib_bits_trim` plus the refit bits when refit is on.

## Checkpoints

`load_checkpoint` accepts both new checkpoints (`model_config` present) and older
ones with only `args`. It loads data via `train.load_data` and reads the
`x_*`/`X_*` and `y_*`/`y_*_norm` key variants.

## Usage

```
python runs/width_vs_precision/eval_trim.py \
  --ckpt runs/allmm/m025_s069.pt runs/yieldcert/ck_friedman2_plain.pt \
  --sigmas 0.069,0.116,0.2 --ks 0,2,3,4,5,6 --dies 20 \
  --tol 1e-6 --max-iter 200 --threads 4 --out runs/width_vs_precision/out/x.json

python runs/width_vs_precision/plot.py runs/width_vs_precision/out/*.json \
  --out runs/width_vs_precision/claim2.png
```

Solver settings: the sanity run used tol 1e-6 and max-iter 200 (the training
defaults). The default tol 1e-7 with max-iter 400 was too slow (about 4 min per
cell) for the grid.

## Sanity results (friedman2, 20 dies, stable-die mean raw RMSE)

See `out/sanity_friedman2.json` and `out/sanity_friedman2.log`.

Not yet done: a nominal (sigma = 0) reference per checkpoint, and the cross-check
of individual cells against the §8 table.
