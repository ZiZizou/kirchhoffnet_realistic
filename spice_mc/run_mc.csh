#!/bin/tcsh
# Run from this folder after verifying the MC model configuration in README.md.
set KIT=~/workarea_GF22_FDX_EXT/kit.gf22fdx_ext.v1.0_4.1_stack19_oa.csh
source $KIT
if ($status != 0) then
  echo "Failed to source GF22FDX environment: $KIT"
  exit 1
endif
if ("`which spectre`" == "") then
  echo "spectre not on PATH after setup; stopping"
  exit 1
endif
spectre ota_mismatch.scs -format psfascii +escchars -raw ./mc_raw > ./spectre_mc.log
if ($status != 0) then
  echo "Spectre failed; inspect spectre_mc.log"
  exit 1
endif
echo "Completed; inspect ./mc_raw and spectre_mc.log; summarize sample gm/Isat/offset externally."
