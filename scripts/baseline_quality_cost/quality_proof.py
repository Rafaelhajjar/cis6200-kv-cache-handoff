"""Accept only exact inherited references or terminally proven new QA jobs."""
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_load,internal_ref

def accepted_generation(reference):
    c.require(c.sha(c.path(reference['path']))==reference['sha256'],'Generation file changed')
    manifest=c.load(reference['path'])
    pins=c.load(c.C/'control/FEATURES-CONFIG.json')['input_pins']
    c.require(manifest['source_sha256']==pins['source_cases']['sha256'] and
        manifest['prompt_sha256']==pins['prompt']['sha256'] and manifest['max_new_tokens']==64,'Generation input/decoding identity changed')
    for field in ('checkpoint','generation_code','input_identity','output','frozen_verification'):
        ref=manifest[field];c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Generation provenance changed: '+field)
    c.require(c.load(manifest['output']['path'])['records']==manifest['records'],'Generation output differs from manifest')
    proof=c.load(manifest['frozen_verification']['path'])
    fixed=c.load(c.C/'control/FIXED-GENERATIONS.json')['generations']
    if reference in fixed.values():
        c.require(proof['models_unchanged'] and proof['model_files_unchanged'] and proof['source_pins_unchanged'] and
            proof['hooks_restored'] and proof['physical_parameter_buffer_hashes']==list(c.original.FROZEN_MODEL_STATE_HASHES),
            'Inherited reference lacks original acceptance proof')
        return manifest,{'kind':'exact_inherited_reference','whitelist':c.ref(c.C/'control/FIXED-GENERATIONS.json')}
    file=c.path(reference['path']);c.require(file.is_relative_to(c.path(c.C/'jobs')) and file.name=='generation.json',
                                            'New generation outside campaign job namespace')
    attempt=file.parent;cfg=internal_load(attempt/'config.json')
    c.require(cfg['entrypoint']=='scripts/baseline_quality_cost/generate.py' and attempt==c.path(c.C/'jobs'/cfg['job']/cfg['attempt']),
              'Generation path/entrypoint identity mismatch')
    parent_ref=c.ref(c.C/'control/jobs'/f'{cfg["job"]}--{cfg["attempt"]}.json');parent=c.load(parent_ref['path'])
    summary_ref=internal_ref(attempt/'summary.json')
    c.require(parent['status']=='complete' and parent['exit_code']==0 and parent['summary_sha256']==summary_ref['sha256'] and
        parent['config_sha256']==c.sha(attempt/'config.json')==proof['config_sha256'] and
        manifest['frozen_verification']==summary_ref and not(attempt/'FAILED.json').exists(),'Generation parent/child not terminally accepted')
    c.require(proof['status']=='complete' and proof['models_unchanged'] and proof['physical_model_files_unchanged'] and
        proof['input_pins_unchanged'] and proof['code_config_unchanged'] and proof['model_hooks_forwards_and_registrations_restored'] and
        proof['models_frozen_and_eval'] and proof['model_parameter_buffer_hashes']==list(c.original.FROZEN_MODEL_STATE_HASHES),
        'New generation lacks frozen state/structure proof')
    c.require(proof['output']==manifest['output'] and proof['records']==manifest['records'] and
        proof['checkpoint']==manifest['checkpoint']==cfg['checkpoint'] and
        all(manifest[k]==cfg[k] for k in ('trial_id','method','step')),'Generation labels/output/checkpoint differ from accepted job')
    return manifest,{'kind':'terminal_new_job','parent':parent_ref,'summary':summary_ref}
