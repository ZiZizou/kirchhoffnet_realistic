#!/usr/bin/env python3
"""Prepare a Spectre HW-copies benchmark from an exportable checkpoint."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from hw import HWConfig, _timemux_enabled
from hw.audit import load_model
from export.spectre_export import build_param_table, export_model
from export.spectre_netlist import render

ARCH_DEFAULTS = {'num_steps_per_stage':40, 'gm_max':4.241970, 'isat_max':16.0}

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path); p.add_argument('--name', required=True)
    p.add_argument('--n-specs', type=int, default=16); p.add_argument('--steps-per-stage', type=int, default=40)
    p.add_argument('--isat-max', type=float, default=16); p.add_argument('--gm-max', type=float, default=4.241970)
    p.add_argument('--out-dir', required=True, type=Path)
    return p

def prepare(checkpoint, name, out_dir, n_specs=16, steps_per_stage=40, isat_max=16, gm_max=4.241970):
    checkpoint=Path(checkpoint).resolve(); out_dir=Path(out_dir).resolve()
    if not checkpoint.is_file(): raise FileNotFoundError(f'checkpoint not found: {checkpoint}')
    cfg_path=checkpoint.parent/'hw_config.json'
    if not cfg_path.is_file(): raise FileNotFoundError(f'missing hardware config beside checkpoint: {cfg_path}')
    cfg=HWConfig.from_json(str(cfg_path))
    if _timemux_enabled(cfg.timemux):
        raise ValueError('unsupported checkpoint: timemux configuration cannot be exported as a faithful HW-copies deck')
    arch={'num_steps_per_stage':steps_per_stage,'gm_max':gm_max,'isat_max':isat_max}
    model=load_model(str(checkpoint),cfg,dtype=torch.float64,arch=arch)
    # export_model is the authoritative architecture capability check; unsupported
    # one-way edges and unmapped parameters raise a descriptive ValueError here.
    dataset=Path.home()/'Documents/ASPDAC_2026/kirchhoff_redesign/ideal/models/canonical_ctle_phase_a_v2.npz'
    if dataset.is_file():
        z=np.load(dataset,allow_pickle=False); inputs=np.asarray(z['specs'][np.asarray(z['test_idx'],dtype=np.int64)[:n_specs]],dtype=np.float64)
    else:
        fallback=ROOT/'tests/golden/data/paper_trial_0011.pt'
        if not fallback.is_file(): raise FileNotFoundError(f'canonical dataset unavailable: {dataset}')
        g=torch.load(fallback,map_location='cpu',weights_only=False); inputs=g['inputs'][:n_specs].double().numpy()
    if len(inputs)<n_specs: raise ValueError(f'only {len(inputs)} input rows available, requested {n_specs}')
    out_dir.mkdir(parents=True,exist_ok=True)
    params=export_model(model,out_dir/'export',mode='hw',fabric='copies',specs=n_specs,hw_config=cfg.to_dict(),hw=cfg)
    render(json.loads((out_dir/'export/params.json').read_text()),out_dir/'export/hrknet.scs',inputs=torch.as_tensor(inputs,dtype=torch.float64))
    units={'Vu_V':params['units']['Vu_V'],'Vcm_V':params['units']['Vcm_V'],'Tu_s':params['units']['Tu_s']}
    (out_dir/'params.json').write_text(json.dumps({'resolved':params['resolved'],'units':units,'mode':'hw','fabric':'copies','specs':n_specs},indent=2)+'\n')
    (out_dir/'inputs.json').write_text(json.dumps(inputs.tolist())+'\n')
    bench={'name':name,'checkpoint':str(checkpoint),'hw_config':str(cfg_path),'n_specs':n_specs,'arch':arch,'canonical_path':str(dataset),'spec_count':len(inputs)}
    (out_dir/'bench.json').write_text(json.dumps(bench,indent=2)+'\n')
    return bench

def main(argv=None):
    a=parser().parse_args(argv)
    try: prepare(a.checkpoint,a.name,a.out_dir,a.n_specs,a.steps_per_stage,a.isat_max,a.gm_max)
    except Exception as e: raise SystemExit(f'prepare: {e}')
    print(f'Prepared {a.name}: {a.out_dir}')
if __name__=='__main__': main()
