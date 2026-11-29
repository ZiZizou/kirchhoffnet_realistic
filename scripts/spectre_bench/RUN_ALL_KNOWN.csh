#!/bin/tcsh -f
# Run available known exportable checkpoints, followed by additional paths.
set repo = `pwd`
mkdir -p results/spectre_bench
set r1 = notebooks/outputs/out_rung_r1/R1_seed100/phase_a_best.pt
set r2 = notebooks/outputs/out_rung_r2/R2_seed100/phase_a_best.pt
set r3 = notebooks/outputs/out_rung_r3/R3_seed100/phase_a_best.pt
foreach ckpt ($r1 $r2)
  if (-e "$repo/$ckpt") then
    set name = $ckpt:h:t
    tcsh scripts/spectre_bench/RUN_SPECTRE_BENCH.csh "$ckpt" "$name"
    if ($status != 0) echo "`date '+%Y-%m-%d %H:%M:%S %z'` FAILED $name" |& tee -a results/spectre_bench/RUN_ALL.log
  else
    echo "`date '+%Y-%m-%d %H:%M:%S %z'` SKIPPED $ckpt unavailable" |& tee -a results/spectre_bench/RUN_ALL.log
  endif
end
if (-e "$repo/$r3") then
 echo "`date '+%Y-%m-%d %H:%M:%S %z'` SKIPPED R3 $r3 timemux unsupported" |& tee -a results/spectre_bench/RUN_ALL.log
else
 echo "`date '+%Y-%m-%d %H:%M:%S %z'` SKIPPED R3 $r3 unavailable and timemux unsupported" |& tee -a results/spectre_bench/RUN_ALL.log
endif
foreach ckpt ($argv)
 set name = `basename "$ckpt" .pt`
 tcsh scripts/spectre_bench/RUN_SPECTRE_BENCH.csh "$ckpt" "$name"
 if ($status != 0) echo "`date '+%Y-%m-%d %H:%M:%S %z'` FAILED $name" |& tee -a results/spectre_bench/RUN_ALL.log
end
exit 0
