#!/bin/tcsh -f
# Invoke from repo root: tcsh scripts/spectre_bench/RUN_SPECTRE_BENCH.csh CKPT NAME
if ($#argv < 2) then
  echo "usage: $0 CHECKPOINT NAME"
  exit 2
endif
set ckpt = "$1"
set name = "$2"
set repo = `pwd`
if ("$ckpt" =~ /*) then
  set ckpt_abs = "$ckpt"
else
  set ckpt_abs = "$repo/$ckpt"
endif
set run = "$repo/results/spectre_bench/$name"
set dryarg = ""
set dryrun = 0
if ($?DRYRUN) then
  if ("$DRYRUN" == "1") then
    set dryarg = "--dry-run"
    set dryrun = 1
  endif
endif
mkdir -p "$run"
set log = "$run/RUN.log"
cd "$run"
echo "`date '+%Y-%m-%d %H:%M:%S %z'` START $name checkpoint=$ckpt" |& tee -a "$log"
set status = 0
"$repo/venv/bin/python" "$repo/scripts/spectre_bench/prepare.py" --checkpoint "$ckpt_abs" --name "$name" --out-dir "$run" >>& "$log"
if ($status != 0) then
  echo "`date '+%Y-%m-%d %H:%M:%S %z'` FAILED prepare" |& tee -a "$log"
  exit 1
endif
if ($dryrun == 1) then
  echo "`date '+%Y-%m-%d %H:%M:%S %z'` SKIPPED Spectre (DRYRUN=1)" |& tee -a "$log"
else
  # Kit setup occurs from the run directory as required by the PDK environment.
  source ~/workarea_GF22_FDX_EXT/kit.gf22fdx_ext.v1.0_4.1_stack19_oa.csh
  spectre -format psfascii export/hrknet.scs +log hrknet.log >>& "$log"
  if ($status != 0) then
    echo "`date '+%Y-%m-%d %H:%M:%S %z'` FAILED Spectre exit=$status" |& tee -a "$log"
    exit 1
  endif
  if (! -e hrknet.raw/tran.tran.tran || `grep -c 'spectre completes with 0 errors' hrknet.log` == 0) then
    echo "`date '+%Y-%m-%d %H:%M:%S %z'` FAILED Spectre success condition not met" |& tee -a "$log"
    exit 1
  endif
endif
"$repo/venv/bin/python" "$repo/scripts/spectre_bench/compare.py" --run-dir "$run" $dryarg >>& "$log"
if ($status != 0) then
 echo "`date '+%Y-%m-%d %H:%M:%S %z'` FAILED compare" |& tee -a "$log"
 exit 1
endif
echo "`date '+%Y-%m-%d %H:%M:%S %z'` DONE $name" |& tee -a "$log"
exit 0
