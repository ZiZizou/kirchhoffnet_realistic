import ast, json, re
from pathlib import Path
base=Path(__file__).parent
p=base/'hrknet_f2_mismatch.ipynb'
d=json.loads(p.read_text())
d['cells']=d['cells'][:5]
c=d['cells'][3]
s=''.join(c['source'])
# Keep one args record per run, including seed and mismatch option.
s=re.sub(r"^.*\(run_dir/'eval_args\.json'\).*\n", '', s, flags=re.M)
needle="cmd=[sys.executable,'train_script.py',*RECIPE,'--epochs',str(EPOCHS),'--seed',str(seed),'--output',str(run_dir)]\n"
s=s.replace(needle, needle+" (run_dir/'eval_args.json').write_text(json.dumps({'argv':RECIPE+['--seed',str(seed)]+(['--hw-mismatch-sigma',SIGMA] if variant=='F2mm' else [])}))\n")
s=s.replace(" data_dirs=sorted(x for x in run_dir.iterdir() if x.is_dir()); data_dir=data_dirs[-1] if data_dirs else run_dir\n metrics={}\n", " data_dirs=sorted(x for x in run_dir.iterdir() if x.is_dir()); data_dir=data_dirs[-1] if data_dirs else run_dir\n picks=sorted(data_dir.rglob('best_model.pt')) or sorted(data_dir.rglob('model.pt')); ckpt=picks[-1] if picks else data_dir/'missing.pt'\n metrics={}\n")
s=s.replace("'checkpoint':str(data_dir/'best_model.pt')", "'checkpoint':str(ckpt)")
c['source']=s.splitlines(keepends=True)
d['cells'][4]['source']=['## Frozen-die evaluation\n','\n','The next cells install and run the Friedman2-specific evaluator on each checkpoint. It reports nominal validation RMSE and frozen-die mismatch results.\n']
helper=(base/'eval_f2_mismatch.py').read_text()
write_cell={'cell_type':'code','execution_count':None,'metadata':{},'outputs':[], 'source':("from pathlib import Path\nPath('/kaggle/working/eval_f2_mismatch.py').write_text("+repr(helper)+")\n").splitlines(keepends=True)}
run_src="""# Evaluate both successful checkpoints, storing one JSON result per checkpoint.
for variant,seed in queue:
 run_dir=OUT/f'{variant}_seed{seed}'; picks=sorted(run_dir.rglob('best_model.pt')) or sorted(run_dir.rglob('model.pt')); ckpt=picks[-1] if picks else None
 if ckpt is None: print('Skipping missing checkpoint',run_dir); continue
 out_json=run_dir/'frozen_die_rmse.json'
 cmd=[sys.executable,'/kaggle/working/eval_f2_mismatch.py',str(ckpt),'--args-json',str(run_dir/'eval_args.json'),'--dies','20','--split','val','--device','cuda','--out',str(out_json)]
 print('EVAL:', ' '.join(cmd), flush=True); subprocess.run(cmd,cwd=REPO,check=True)
print('Frozen-die metrics saved under',OUT)
"""
run_cell={'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':run_src.splitlines(keepends=True)}
d['cells'].extend([write_cell,run_cell])
d['cells'][0]['source']=['# HR-KNet Friedman2: nominal vs mismatch-aware\n','\n','Historical `hw-refactor` Friedman2 recipe. Requires Kaggle secret `GITHUB_TOKEN` with repository access. Outputs/checkpoints and frozen-die JSON metrics are saved under `/kaggle/working/hrknet_f2_mismatch`.\n']
for i,cell in enumerate(d['cells']):
 if cell['cell_type']=='code': ast.parse(''.join(cell['source']),filename=f'{p}:cell{i}')
p.write_text(json.dumps(d,indent=1)+'\n')
print('notebook JSON and code cells valid')
