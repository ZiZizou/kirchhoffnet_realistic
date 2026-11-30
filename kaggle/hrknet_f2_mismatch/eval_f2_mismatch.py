#!/usr/bin/env python3
"""Frozen-die Friedman2 RMSE evaluator for train_script.py checkpoints.

Run from the HR-KNet checkout: python /path/to/eval_f2_mismatch.py CKPT --args-json run_args.json
The args JSON contains the exact training argv (excluding executable/output/epochs/seed).
"""
import argparse, json, math, os, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('checkpoint'); p.add_argument('--args-json', required=True)
p.add_argument('--dies', type=int, default=20); p.add_argument('--batch-size', type=int, default=512)
p.add_argument('--out', required=True); p.add_argument('--split', choices=['val','test'], default='val')
p.add_argument('--device', default='cpu')
cli = p.parse_args()
repo = Path.cwd()
sys.path.insert(0, str(repo))
import train_script as ts
from hw.cli import setup_hw_config
from hw import hw_or_none
from cell_library import make_cell_library
from topology import build_net_from_preset
from scripts.eval_mismatch_mc import FrozenDie, find_mismatch

# Replay exact CLI args by using the trainer's own parser/defaults; the notebook
# records all arguments so topology, cell library, and hardware config agree.
raw=json.load(open(cli.args_json))
argv=raw['argv'] if isinstance(raw,dict) else raw
ap=argparse.ArgumentParser(); ts._add_argparse_args(ap)
a=ap.parse_args(argv)
a.problem='friedman2'
a.output=Path('/tmp/hrknet_eval'); a.device=cli.device
# MismatchState has no trainable tensors, so enable it for nominal-only training checkpoints too.
a.hw_mismatch_sigma={'isat':.05,'g':.10,'a':.01,'b':.01,'theta':.1}
a.hw_mismatch_eval=False
hw_cfg=setup_hw_config(a, output_dir=str(a.output)); hw=hw_or_none(hw_cfg)
# Match train_script's preset and network construction for this checked-in recipe.
lib_name=a.cell_library or ts.PRESETS[a.problem].get('cell_library','tanh_free')
lib=make_cell_library(lib_name,gm_min=a.gm_min,gm_max=a.gm_max,isat_min=a.isat_min,isat_max=a.isat_max)
if a.hidden_family is not None:
    ts.PRESETS[a.problem]=ts._make_dynamic_preset(problem=a.problem,hidden_family=a.hidden_family,
      num_hidden=a.num_hidden or 11,num_stages=a.num_stages or 1,edge_repeats=a.edge_repeats if a.edge_repeats is not None else 2,
      grid_size=a.grid_size,bidirectional=a.bidirectional,write_mode_override=a.write_mode,
      read_mode_override=a.read_mode,small_world_k=a.small_world_k,small_world_p=a.small_world_p,
      small_world_seed=a.small_world_seed or a.seed,leak_mode=a.leak,leak_constant=a.leak_constant,
      t_span=a.t_span,num_steps=a.num_steps)
active=ts.PRESETS[a.problem]
for st in active.get('stages',[]):
    if a.num_steps is not None: st['num_steps']=round(a.num_steps/(a.num_stages or len(active['stages'])))
    if a.t_span is not None: st['t_span']=a.t_span/(a.num_stages or len(active['stages']))
boundary=json.loads(a.boundary_fan_out) if a.boundary_fan_out else None
boundary={int(k):v for k,v in boundary.items()} if boundary else None
readout_mode, senses={'linear':('ota_mesh',1),'temporal':('ota_mesh',1),'shared':('shared_sense',1),'shared-x2':('shared_sense',2)}[a.readout]
net=build_net_from_preset(a.problem,cell_lib=lib,write_mode=a.write_mode,read_mode=a.read_mode,
 write_idx=ts._parse_int_list(a.write_idx),read_idx=ts._parse_int_list(a.read_idx),leak_mode=a.leak,
 leak_constant=a.leak_constant,encoder_type=a.encoder_type,decoder_type=a.decoder_type,
 encoder_hidden_dim=a.encoder_hidden_dim,decoder_hidden_dim=a.decoder_hidden_dim,
 read_only_source=a.read_only_source,freeze_read=a.freeze_read,freeze_boundary=a.freeze_boundary,
 freeze_temporal_read=a.freeze_temporal_read,interstage_activation=a.interstage_activation,
 interstage_residual_rank=a.interstage_residual_rank,boundary_fan_out=boundary,
 enable_temporal_readout=a.readout!='linear',readout_mode=readout_mode,readout_senses_per_node=senses,
 vca_enabled=a.vca,vca_rank=a.vca_rank,vca_bias=a.vca_bias,vca_core_enabled=a.vca_core,
 vca_gate_shunt=a.vca_gate_shunt,vca_separate_core_bus=a.vca_separate_core_bus,
 x_max=a.x_max,c_eff=a.c_eff,learnable_clip_sharpness=a.learnable_clip_sharpness,
 clip_sharpness_init=a.clip_sharpness_init,clip_sharpness_min=a.clip_sharpness_min,
 clip_sharpness_max=a.clip_sharpness_max,gln_rails=a.gln_rails,gln_B=a.gln_B,
 gln_rank=a.gln_rank,gln_alpha_init=a.gln_alpha_init,gln_families=a.gln_families,hw=hw).to(cli.device)
net.load_state_dict(torch.load(cli.checkpoint,map_location=cli.device,weights_only=True)); net.eval()
params=sum(q.numel() for q in net.parameters() if q.requires_grad)
# Exact make_data_friedman2 inputs, targets and train-derived normalization stats.
tr, va, _, stats=ts.make_data_friedman2(cli.batch_size,noise_std=a.target_noise_std,val_size=4000,normalize_inputs=a.normalize_inputs)
if cli.split=='val': loader=va; labels=torch.cat([y for _,y in loader]); xs=torch.cat([x for x,_ in loader])
else:
    torch.manual_seed(42); unit=torch.rand(20000,4); ranges=ts._FRIEDMAN2_RANGES
    u=torch.tensor(ranges[0])+unit*torch.tensor(ranges[1]-ranges[0]) if False else None
    # ranges is [(low,high), ...]
    r=torch.as_tensor(ranges,dtype=torch.float32); u=r[:,0]+unit*(r[:,1]-r[:,0])
    torch.manual_seed(42); train_u0=ts._scale_lhs_to_ranges(ts._lhs_samples(20000,4,seed=42),ranges)
    u_min=train_u0.amin(0); u_rng=(train_u0.amax(0)-u_min).clamp(min=1e-8)
    torch.manual_seed(2027); unit=torch.rand(4000,4); u=r[:,0]+unit*(r[:,1]-r[:,0]); xs=(u-u_min)/u_rng
    yy=ts._friedman2(u).unsqueeze(1); labels=(yy-stats['y_mean'])/stats['y_std']
    loader=DataLoader(TensorDataset(xs,labels),batch_size=cli.batch_size,shuffle=False)

def rmse():
    sq=0.; n=0
    with torch.no_grad():
      for x,y in loader:
        pred,_=net(x.to(cli.device),store_trajectory=False); pred=pred.reshape(-1); yy=y.to(cli.device).reshape(-1)
        raw_pred=pred*stats['y_std']+stats['y_mean']; raw_y=yy*stats['y_std']+stats['y_mean']
        sq+=float(((raw_pred-raw_y)**2).sum()); n+=len(y)
    return math.sqrt(sq/n)

def evaluate(sigmas,seed):
    mm=find_mismatch(net)
    if mm is None: raise RuntimeError('Checkpoint model has no MismatchState; ensure hardware mismatch config is enabled')
    mm.sigma=sigmas; mm.eval_on=True
    with FrozenDie(mm,seed): return rmse()

# Nominal computed with gate disabled; sigma-zero control checked separately.
mm=find_mismatch(net)
if mm is None: raise RuntimeError('No mismatch state in rebuilt model; train with --hw-mismatch-sigma')
mm.eval_on=False
nominal=rmse(); base={'isat':.05,'g':.10,'a':.01,'b':.01,'theta':.1}
scales={}
for scale in (.5,1.,2.):
    vals=[evaluate({k:v*scale for k,v in base.items()},i) for i in range(cli.dies)]
    scales[str(scale)]={'mean':sum(vals)/len(vals),'std':torch.tensor(vals).std(unbiased=False).item(),'worst':max(vals),'degradation_percent_mean':100*(sum(vals)/len(vals)/nominal-1),'dies':vals}
gonly={}
for scale in (.5,1.,2.):
    vals=[evaluate({'isat':0.,'g':.10*scale,'a':0.,'b':0.,'theta':0.},i) for i in range(cli.dies)]
    gonly[str(scale)]={'mean':sum(vals)/len(vals),'std':torch.tensor(vals).std(unbiased=False).item(),'worst':max(vals),'degradation_percent_mean':100*(sum(vals)/len(vals)/nominal-1),'dies':vals}
zero=evaluate({k:0. for k in base},0)
out={'checkpoint':str(Path(cli.checkpoint).resolve()),'split':cli.split,'nominal_rmse_orig':nominal,
 'sigma_scales':scales,'g_only':gonly,
 'sigma_zero_rmse_orig':zero,'sigma_zero_matches_nominal':abs(zero-nominal)<1e-7,'trainable_parameters':params,'dies':cli.dies}
Path(cli.out).write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
