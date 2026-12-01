#!/usr/bin/env python3
"""Transparent first-order OTA-C power/mismatch/speed budget; stdlib only."""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/power/power_budget.json"
VDD, C_OTA, OVERHEAD, KBT = 0.8, 2.0, 0.20, 1.380649e-23 * 300
# Spectre bias sweep, RVT 2um/1um NF2 mirror: (tail A, gm/Id V^-1, sigma fraction).
PTS = [(28e-9,33.9,.119),(280e-9,30.4,.120),(2.8e-6,19.1,.069),(14e-6,11.0,.037)]
# First-order threshold equivalent fit; 3.5mV reproduces the sweep within ~1pp.
SIGMA_VT, SIGMA_FLOOR = 3.5e-3, 0.002
TASKS = {"F2":{"n":21,"d":4,"n_out":1}, "F1":{"n":57,"d":10,"n_out":1}, "smooth2d":{"n":62,"d":2,"n_out":1}}
CAPS=[2e-3,2e-4,20e-6]

def interp_log(x, col):
    if x <= PTS[0][0]: return PTS[0][col]
    if x >= PTS[-1][0]: return PTS[-1][col]
    for left,right in zip(PTS,PTS[1:]):
        a,b=left[0],right[0]
        if a <= x <= b:
            va,vb=left[col],right[col]
            f=math.log(x/a)/math.log(b/a)
            return va+(vb-va)*f

def gm_id(i): return interp_log(i,1)
def sigma(i): return SIGMA_VT*gm_id(i)+SIGMA_FLOOR

def groups(n,d,no): return {"W":n*n,"U":n*d,"leak":n,"readout":no*n,"skip":d}
def evaluate(i,c):
    g=gm_id(i); gm=i*g; tau=c/gm; settle=25*tau
    return {"tail_current_A":i,"gm_over_Id_V_inv":g,"sigma_gm_fraction":sigma(i),"gm_S":gm,"tau_s":tau,"settle_s":settle,"energy_J":None,"throughput_inferences_s":1/settle}

# Sensitivity weights from W-only-mismatch-aware component ablation RMSEs (§4).
SENS={"W":11.1,"U":51.3,"leak":23.2,"readout":26.4,"skip":51.3}
def alloc(counts,power):
    # Optimize group currents in log-domain by deterministic coordinate search.
    cap=power*(1-OVERHEAD)/(VDD*C_OTA); keys=list(counts)
    xs=[math.log(cap/sum(counts.values()))]*len(keys)
    def cost(v):
        curr=[math.exp(z) for z in v]
        if sum(counts[k]*x for k,x in zip(keys,curr)) > cap*(1+1e-12): return 1e99
        return sum((SENS[k]**2)*counts[k]*sigma(x)**2 for k,x in zip(keys,curr))
    # Pairwise current transfers preserve the total current budget and allow
    # high-sensitivity groups to receive more bias than uniform allocation.
    for _ in range(100):
        changed=False
        for a in range(len(keys)):
          for b in range(a+1,len(keys)):
            ia,ib=math.exp(xs[a]),math.exp(xs[b])
            budget=counts[keys[a]]*ia+counts[keys[b]]*ib
            lo=max(1e-12,(budget-cap)/counts[keys[a]])
            hi=(budget-1e-12*counts[keys[b]])/counts[keys[a]]
            best=cost(xs); bestpair=(ia,ib)
            for step in range(65):
              x=lo+(hi-lo)*step/64; y=(budget-counts[keys[a]]*x)/counts[keys[b]]
              trial=xs[:]; trial[a]=math.log(max(x,1e-12)); trial[b]=math.log(max(y,1e-12))
              q=cost(trial)
              if q<best: best=q; bestpair=(x,y)
            if best < cost(xs)-1e-15:
              xs[a]=math.log(bestpair[0]); xs[b]=math.log(bestpair[1]); changed=True
        if not changed: break
    return {k:math.exp(x) for k,x in zip(keys,xs)}

result={"assumptions":{"VDD_V":VDD,"c_ota_tail_plus_branches":C_OTA,"bias_overhead_fraction":OVERHEAD,"kT_J_at_300K":KBT,"sigma_VT_equiv_V":SIGMA_VT,"sigma_floor_fraction":SIGMA_FLOOR,"settling_tau_multiple":25,"capacitance_F":[50e-15,200e-15],"smooth2d_hidden_from_runs_s2d_final_log":62,"n_out":1},"tasks":{}}
for name,t in TASKS.items():
 n,d,no=t["n"],t["d"],t["n_out"]; gs=groups(n,d,no); total=sum(gs.values())
 rec={"n":n,"d":d,"n_out":no,"ota_groups":gs,"N_OTA":total,"caps":{}}
 for p in CAPS:
  i=p*(1-OVERHEAD)/(VDD*C_OTA*total)
  rec["caps"][str(int(p*1e6))+"uW"]={}
  for c in (50e-15,200e-15):
   row=evaluate(i,c); row["energy_J"]=p*row["settle_s"]; row["capacitance_F"]=c
   rec["caps"][str(int(p*1e6))+"uW"][str(int(c*1e15))+"fF"]=row
  if p==2e-3:
   currents=alloc(gs,p); rec["sensitivity_weighted_2mW"]={k:{"N":gs[k],"tail_current_A":v,"sigma_gm_fraction":sigma(v)} for k,v in currents.items()}
 result["tasks"][name]=rec
OUT.write_text(json.dumps(result,indent=2)+"\n")
print(OUT)
