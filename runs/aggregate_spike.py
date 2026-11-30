#!/usr/bin/env python3
"""Aggregate feasibility spike files; emit structured tables and raw JSON."""
import glob,json,os,statistics as st,re
ROOT='.'
def readj(p):
 try:
  with open(p) as f:return json.load(f)
 except Exception:return None
def logrec(p):
 rec=[]; final=None
 try:
  for line in open(p):
   try:
    d=json.loads(line)
    if isinstance(d,dict):
     if 'epoch' in d: rec.append(d)
     if 'final_evaluation' in d: final=d['final_evaluation']
   except: pass
 except: pass
 return rec,final
def mean_sd(vals):
 vals=[x for x in vals if isinstance(x,(int,float))]
 return (st.mean(vals),st.stdev(vals) if len(vals)>1 else 0) if vals else (None,None)
def fmt(v): return 'NA' if v is None else f'{v:.5g}'
def table_logs(pattern,label):
 rows=[]
 for p in sorted(glob.glob(pattern)):
  rec,fin=logrec(p)
  if not rec and not fin: continue
  best=min(rec,key=lambda x:x.get('val_rmse_raw',float('inf'))) if rec else {}
  caps=max([x.get('cap_hits',0) or 0 for x in rec] or [0]); it=max([x.get('fwd_iters_max',0) or 0 for x in rec] or [0])
  margin=min([x.get('structural_margin') for x in rec if isinstance(x.get('structural_margin'),(int,float))] or [fin.get('min_structural_margin') if fin else None] or [None])
  rows.append({'file':p,'epochs':len(rec),'best_epoch':best.get('epoch',fin.get('best_epoch') if fin else None),'val_raw':best.get('val_rmse_raw',fin.get('best_val_rmse_raw') if fin else None),'val_norm':best.get('val_rmse_norm',best.get('val_rmse_normalized')),'test_raw':fin.get('test_rmse_raw') if fin else None,'test_norm':fin.get('test_rmse_norm',fin.get('test_rmse_normalized')) if fin else None,'params':fin.get('parameter_count') if fin else best.get('parameter_count'),'caps_max':caps,'fwd_iter_max':it,'min_margin':margin,'wall_sec':fin.get('wall_time_sec') if fin else None})
 print('\n##',label)
 print('file | epochs | best ep | val raw/norm | test raw/norm | params | cap max | iters max | min margin | sec')
 for r in rows: print(os.path.basename(r['file']),r['epochs'],r['best_epoch'],fmt(r['val_raw'])+'/'+fmt(r['val_norm']),fmt(r['test_raw'])+'/'+fmt(r['test_norm']),r['params'],r['caps_max'],r['fwd_iter_max'],fmt(r['min_margin']),fmt(r['wall_sec']),sep=' | ')
 return rows
allrows=[]
for pat,label in [('runs/f2_final/u_*.log','F2 primary u'),('runs/f2_final/uz_*.log','F2 primary uz'),('runs/f2_final/pareto*.log','F2 Pareto'),('runs/f1_final/*.log','F1'),('runs/s2d_final/*.log','smooth2d'),('runs/f2_sweep/*.log','F2 sweeps'),('runs/friedman1_sweep/*.log','F1 sweeps'),('runs/smooth2d_sweep/*.log','smooth sweeps'),('runs/robust/train_*.log','Robust training')]: allrows+=table_logs(pat,label)
print('\n## Means by main dataset/config')
for prefix in ('runs/f2_final/u_lr01','runs/f2_final/uz_lr01','runs/f2_final/u_lr02','runs/f1_final/u_lr01','runs/f1_final/uz_lr02','runs/s2d_final/u_lr01'):
 rr=[r for r in allrows if r['file'].startswith(prefix) and r['test_raw'] is not None]
 if rr:
  print(prefix,'n',len(rr),'val raw',mean_sd([r['val_raw'] for r in rr]),'val norm',mean_sd([r['val_norm'] for r in rr]),'test raw',mean_sd([r['test_raw'] for r in rr]),'test norm',mean_sd([r['test_norm'] for r in rr]),'params',rr[0]['params'])
print('\n## Solver JSON')
sol={}
for p in sorted(glob.glob('runs/solvers/m*_val.json')):
 d=readj(p); sol[p]=d
 if d:
  print(os.path.basename(p))
  for k,v in d.get('solvers',{}).items(): print(k,v.get('stats'), 'max_abs_u_err',v.get('max_abs_u_err'))
print('\n## Convergence')
for p in sorted(glob.glob('runs/robust/logs/conv_*.log')):
 print(os.path.basename(p));
 for line in open(p):
  if line.strip(): print(line.strip())
print('\n## Mismatch MC JSON compact')
mc={}
for p in sorted(glob.glob('runs/robust/mc/*.json')+glob.glob('runs/robust/mc_aware/*.json')):
 d=readj(p); mc[p]=d
 print(os.path.basename(p),json.dumps(d,sort_keys=True)[:1800] if d else 'unreadable')
print('\n## Component diagnosis')
d=readj('runs/mm_diag/diagnose.json'); print(json.dumps(d,indent=2) if d else 'missing')
print('\n## MLP tuned complete configurations')
mlps={}
for p in sorted(glob.glob('bench/results/mlp_tuned*.json')):
 d=readj(p); mlps[p]=d; by={}
 if d:
  for r in d.get('runs',[]): by.setdefault((r.get('dataset'),r.get('lr'),r.get('batch_size'),r.get('activation')),[]).append(r)
 for k,rs in by.items():
  if len(rs)>=3:
   print(os.path.basename(p),k,'n',len(rs),'params',rs[0].get('params'),'val raw/norm',mean_sd([r.get('val_rmse_raw') for r in rs]),mean_sd([r.get('val_rmse_norm') for r in rs]),'test raw/norm',mean_sd([r.get('test_rmse_raw') for r in rs]),mean_sd([r.get('test_rmse_norm') for r in rs]))
print('\n## MLP baseline')
print(json.dumps(readj('bench/results/mlp_baseline.json'),indent=2)[:5000])
print('\n## Compliance training final/last')
for p in glob.glob('runs/robust/train_*.log'):
 rec,fin=logrec(p)
 print(p,'final',fin,'last_epoch',rec[-1] if rec else None)
out={'training':allrows,'solvers':sol,'mc':mc,'diagnosis':d,'mlp_tuned':mlps}
with open('runs/spike_tables.json','w') as f:json.dump(out,f,indent=2,default=str)
print('\nWrote runs/spike_tables.json')
