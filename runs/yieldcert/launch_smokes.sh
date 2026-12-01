#!/bin/bash
cd /home/annaik/Documents/DEQ_experiments
rm -f runs/yieldcert/smoke_times.txt runs/yieldcert/smoke_*.json runs/yieldcert/smoke_*.log runs/yieldcert/ck_*.pt
setsid bash runs/yieldcert/run_smokes.sh > runs/yieldcert/smoke_driver.log 2>&1 < /dev/null &
disown
echo launched
