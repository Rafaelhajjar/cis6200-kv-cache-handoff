"""A written manifest is insufficient without matching terminal acceptance."""
from pathlib import Path
import sys,pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.quality_proof import accepted_generation

def test_new_manifest_requires_parent_and_exact_accepted_output(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path)
    def put(relative,value):c.write(c.path(relative),value);return c.ref(relative)
    pins={'source_cases':{'sha256':'s'*64},'prompt':{'sha256':'p'*64}}
    put(c.C/'control/FEATURES-CONFIG.json',{'input_pins':pins});put(c.C/'control/FIXED-GENERATIONS.json',{'generations':{}})
    folder=c.C/'jobs/fake/v1';checkpoint=put(c.C/'checkpoints/fake.json',{'weights':'fixture'})
    cfg={'job':'fake','attempt':'v1','entrypoint':'scripts/baseline_quality_cost/generate.py','trial_id':'f','method':'dense_qa','step':960,'checkpoint':checkpoint}
    cfg_ref=put(folder/'config.json',cfg);records=[{'case_id':'q','answer':'supported','token_ids':[4,151645]}]
    output=put(folder/'output.json',{'records':records});code=put(folder/'code.json',{});identity=put(folder/'identity.json',{})
    summary={'status':'complete','config_sha256':cfg_ref['sha256'],'models_unchanged':True,'physical_model_files_unchanged':True,
        'input_pins_unchanged':True,'code_config_unchanged':True,'model_hooks_forwards_and_registrations_restored':True,
        'models_frozen_and_eval':True,'model_parameter_buffer_hashes':list(c.original.FROZEN_MODEL_STATE_HASHES),
        'output':output,'records':records,'checkpoint':checkpoint}
    summary_ref=put(folder/'summary.json',summary)
    manifest={'checkpoint':checkpoint,'generation_code':code,'input_identity':identity,'output':output,'frozen_verification':summary_ref,
        'source_sha256':'s'*64,'prompt_sha256':'p'*64,'max_new_tokens':64,'records':records,'trial_id':'f','method':'dense_qa','step':960}
    manifest_ref=put(folder/'generation.json',manifest);parent_path=c.C/'control/jobs/fake--v1.json'
    parent={'status':'failed_or_interrupted','exit_code':1,'summary_sha256':summary_ref['sha256'],'config_sha256':cfg_ref['sha256']};put(parent_path,parent)
    with pytest.raises(ValueError,match='terminally'):accepted_generation(manifest_ref)
    parent.update(status='complete',exit_code=0);put(parent_path,parent)
    assert accepted_generation(manifest_ref)[1]['kind']=='terminal_new_job'
    summary['records']=[{'case_id':'q','answer':'different','token_ids':[5,151645]}];summary_ref=put(folder/'summary.json',summary)
    parent['summary_sha256']=summary_ref['sha256'];put(parent_path,parent)
    manifest['frozen_verification']=summary_ref;manifest_ref=put(folder/'generation.json',manifest)
    with pytest.raises(ValueError,match='labels/output/checkpoint'):accepted_generation(manifest_ref)
