"""Fast tests for reusable Spectre benchmark mapping and CLI."""
import json
import numpy as np
import pytest
import torch
from scripts.spectre_bench import prepare, compare

def test_cli_parsing():
    a=prepare.parser().parse_args(['--checkpoint','x.pt','--name','n','--out-dir','out'])
    assert a.n_specs==16 and a.steps_per_stage==40 and a.isat_max==16 and a.gm_max==4.241970
    c=compare.parser().parse_args(['--run-dir','out','--dry-run'])
    assert c.dry_run

def test_prepare_refuses_timemux(monkeypatch,tmp_path):
    class Config: timemux={'enable': True}
    ck=tmp_path/'model.pt'; ck.touch(); (tmp_path/'hw_config.json').touch()
    monkeypatch.setattr(prepare.HWConfig,'from_json',lambda *_:Config())
    with pytest.raises(ValueError,match='timemux'):
        prepare.prepare(ck,'x',tmp_path/'out')

def test_synthetic_mapping_and_logits(tmp_path):
    # Compact synthetic resolved graph exercises exactly the physical mapping and readout.
    resolved={'units':{'vu':0.07},'stages':[{'solver':{'t_span':1.0},'num_nodes':2,'topology':{'readout_dst_start':0}}],
      'topology':{'readout_count':2},'readout':{'gain':[1.,1.],'bias':[0.,0.],'tanh_gain':[0.,0.],'relu_gain':[0.,0.],'relu_threshold':[0.,0.], 'post_transfer':{'kind':'identity'}}}
    # Patch transfer to identity: the test targets waveform mapping/readout arithmetic.
    import export.netlist_interp as ni
    old=ni._transfer; ni._transfer=lambda x,_:x
    try:
      expected=np.array([[[.1,.2],[.3,.4]],[[.5,.6],[.7,.8]]])
      t=np.array([0.,1.]); raw={}
      for spec in range(2):
       raw[f'n{spec}_0_0']=np.column_stack((t,.4+.07*expected[spec,:,0]))
       raw[f'n{spec}_0_1']=np.column_stack((t,.4+.07*expected[spec,:,1]))
      got=compare.map_traces(raw,resolved,[t],2,{'Vu_V':.07,'Vcm_V':.4,'Tu_s':1.})
      assert np.max(np.abs(got[0]-expected))<1e-6
      assert np.max(np.abs(compare.logits_from_traces(got,resolved)-expected[:,-1,:]))<1e-6
      bad=dict(raw); bad['n0_0_0'],bad['n1_0_0']=raw['n1_0_0'],raw['n0_0_0']
      assert np.max(np.abs(compare.map_traces(bad,resolved,[t],2,{'Vu_V':.07,'Vcm_V':.4,'Tu_s':1.})[0]-expected))>1e-6
    finally: ni._transfer=old
