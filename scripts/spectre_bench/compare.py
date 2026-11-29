#!/usr/bin/env python3
"""Compare measured or interpreter-stand-in traces with reference integrations."""
from __future__ import annotations
import argparse,csv,json,os,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
torch.set_num_threads(2)
from export.netlist_interp import simulate

def parser():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir',required=True,type=Path); p.add_argument('--dry-run',action='store_true'); return p

def cache_key(bench):
 ck=Path(bench['checkpoint']); st=ck.stat()
 return {'checkpoint_path':str(ck.resolve()),'checkpoint_mtime_ns':st.st_mtime_ns,'spec_count':int(bench['spec_count']),'step_counts':[16000,1000,40]}

def references(params,x,bench,cache):
 key=cache_key(bench)
 if cache.exists():
  try:
   with np.load(cache,allow_pickle=False) as z:
    if json.loads(str(z['cache_key'].item()))==key:
     d={k:z[k] for k in z.files if k!='cache_key'}; n=int(d['stage_count'])
     return ({s:[d[f'x{s}_{i}'] for i in range(n)] for s in key['step_counts']},{s:[d[f't{s}_{i}'] for i in range(n)] for s in key['step_counts']},{s:d[f'logits{s}'] for s in key['step_counts']})
  except Exception: pass
 x_t=torch.as_tensor(x,dtype=torch.float64); traces={}; times={}; logits={}
 for step in key['step_counts']:
  r=simulate(params,x_t,return_trajectory=True,steps_per_stage=step)
  traces[step]=[a.detach().cpu().numpy() for a in r['stage_trajectories']]; times[step]=[a.detach().cpu().numpy() for a in r['stage_times']]; logits[step]=r['logits'].detach().cpu().numpy()
 payload={'cache_key':np.asarray(json.dumps(key)),'stage_count':np.asarray(len(traces[40]))}
 for s in key['step_counts']:
  payload[f'logits{s}']=logits[s]
  for i,(xx,tt) in enumerate(zip(traces[s],times[s])): payload[f'x{s}_{i}']=xx; payload[f't{s}_{i}']=tt
 np.savez_compressed(cache,**payload); return traces,times,logits

def map_traces(raw,resolved,times,count,units):
 vu,vcm,tu=(float(units[k]) for k in ('Vu_V','Vcm_V','Tu_s'))
 if vu!=float(resolved['units']['vu']): raise RuntimeError('top-level Vu_V does not match resolved.units.vu')
 arrays=[]; offset=0.
 for si,stage in enumerate(resolved['stages']):
  span=float(stage['solver']['t_span'])*tu; a=np.empty((count,len(times[si]),int(stage['num_nodes'])))
  for spec in range(count):
   for ni in range(int(stage['num_nodes'])):
    name=f'n{spec}_{si}_{ni}'
    if name not in raw: raise RuntimeError(f'missing Spectre trace {name}')
    v=np.asarray(raw[name],dtype=np.float64); mask=(v[:,0]>=offset-1e-14)&(v[:,0]<=offset+span+1e-14)
    if mask.sum()<2: raise RuntimeError(f'fewer than two samples for {name}')
    a[spec,:,ni]=np.interp(times[si],(v[mask,0]-offset)/tu,(v[mask,1]-vcm)/vu)
  arrays.append(a); offset+=span
 return arrays

def logits_from_traces(observed,resolved):
 from export.netlist_interp import _transfer
 last=len(resolved['stages'])-1; start=int(resolved['stages'][last]['topology']['readout_dst_start']); n=int(resolved['topology']['readout_count']); state=observed[last][:,-1,start:start+n]; rd=resolved['readout']
 y=np.asarray(rd['gain'])*state+np.asarray(rd['bias'])+np.asarray(rd['tanh_gain'])*np.tanh(state)+np.asarray(rd['relu_gain'])*np.maximum(state-np.asarray(rd['relu_threshold']),0.)
 return _transfer(torch.as_tensor(y,dtype=torch.float64),{'in_nodes':y.shape[1],'out_nodes':y.shape[1],**rd['post_transfer']}).cpu().numpy()

def run(run_dir,dry_run=False):
 run_dir=Path(run_dir).resolve(); bench=json.loads((run_dir/'bench.json').read_text()); pack=json.loads((run_dir/'params.json').read_text()); resolved=pack['resolved']; x=np.asarray(json.loads((run_dir/'inputs.json').read_text()),dtype=np.float64)
 traces,times,logits=references(resolved,x,bench,run_dir/'refs.npz'); dry=dry_run or os.environ.get('DRYRUN')=='1'
 if dry: observed,tobs,obslog=traces[1000],times[1000],logits[1000]; label='1000-step interpreter stand-in'
 else:
  from scripts.spectre.characterize import psf_waveforms
  raw=psf_waveforms(run_dir/'hrknet.raw/tran.tran.tran'); observed=map_traces(raw,resolved,times[40],len(x),pack['units']); tobs=times[40]; obslog=logits_from_traces(observed,resolved); label='Spectre PSF'
 rows=[]
 for si in range(len(x)):
  row={'spec_index':si}
  for ref in (16000,40,1000):
   es=[]
   for stage,yobs in enumerate(observed):
    if ref==1000 and dry: continue
    for ni in range(yobs.shape[-1]): es.append(float(np.max(np.abs(yobs[si,:,ni]-np.interp(tobs[stage],times[ref][stage],traces[ref][stage][si,:,ni])))))
   row[f'max_stage_x_vs_{ref}']=max(es,default=0.); row[f'max_logit_vs_{ref}']=float(np.max(np.abs(obslog[si]-logits[ref][si])))
  rows.append(row)
 # Same evaluator/10% threshold and model arch as benchmark.
 from hw import HWConfig
 from hw.audit import load_model
 from scripts.eval_paper_checkpoint import load_zig,DEFAULT_ZIG_DIR
 from ctle_dagger_common import StudentEvaluator
 from ctle_metrics_config import DEGRADE_REL_THRESHOLD
 cfg=HWConfig.from_json(bench['hw_config']); model=load_model(bench['checkpoint'],cfg,dtype=torch.float32,arch=bench['arch'])
 zd,sx,sy,zcfg=load_zig(DEFAULT_ZIG_DIR,'cpu'); ev=StudentEvaluator(model,sx,zd,zcfg['eye_scale_h'],zcfg['eye_scale_w'],zcfg['eye_scale_j'],sy,torch.device('cpu'))
 flags,_=ev.identify_failures(x.astype(np.float32),threshold=DEGRADE_REL_THRESHOLD,logits=torch.as_tensor(obslog,dtype=torch.float32)); fobs=np.asarray(flags).reshape(-1)
 f40,_=ev.identify_failures(x.astype(np.float32),threshold=DEGRADE_REL_THRESHOLD,logits=torch.as_tensor(logits[40],dtype=torch.float32)); agreement=float(np.mean(fobs==np.asarray(f40).reshape(-1)))
 with (run_dir/f"{bench['name']}_per_spec.csv").open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 metrics={'per_spec_csv':str(run_dir/f"{bench['name']}_per_spec.csv"),'flag_agreement_10pct_observed_vs_40':agreement,'spectre_data_available':not dry,'observed_trace_source':label,'references':{str(ref):{'max_stage_x_error':max(r[f'max_stage_x_vs_{ref}'] for r in rows),'max_logit_error':max(r[f'max_logit_vs_{ref}'] for r in rows),'data_kind':label} for ref in (16000,40,1000)}}
 (run_dir/'m2_compare.json').write_text(json.dumps(metrics,indent=2)+'\n')
 md=['# Spectre benchmark comparison','','**Data provenance:** '+label+'.','', '| Reference | Max per-stage x error | Max logit error | 10% ZIG flag agreement | Observed data |','|---|---:|---:|---:|---|']
 for ref,title in ((16000,'16000-step high-resolution interpreter reference'),(40,'40-step trained model'),(1000,'1000-step interpreter')):
  r=metrics['references'][str(ref)]; md.append(f"| {title} | {r['max_stage_x_error']:.6g} | {r['max_logit_error']:.6g} | {agreement:.0%} | {label} |")
 md+=['','Per-spec results: `'+f"{bench['name']}_per_spec.csv`",'']
 (run_dir/'summary.md').write_text('\n'.join(md)); return metrics

def main(argv=None):
 a=parser().parse_args(argv); print(json.dumps(run(a.run_dir,a.dry_run),sort_keys=True))
if __name__=='__main__': main()
