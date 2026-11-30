#!/bin/tcsh
# Run all MC cases (lead). Usage (from any dir):
#   cd ~/workarea_GF22_FDX_EXT && source ./kit.gf22fdx_ext.v1.0_4.1_stack19_oa.csh && tcsh ~/Documents/DEQ_experiments/spice_mc/run_cases.csh
cd ~/Documents/DEQ_experiments/spice_mc
../venv/bin/python mc_extract.py gen
foreach c (a1_28n a4_28n a16_28n a1_100n ctrl_a1_28n)
  rm -rf raw_$c
  spectre decks/case_$c.scs -format psfascii +escchars -raw ./raw_$c >& log_$c.txt
  echo "$c exit $status"
end
../venv/bin/python mc_extract.py extract
