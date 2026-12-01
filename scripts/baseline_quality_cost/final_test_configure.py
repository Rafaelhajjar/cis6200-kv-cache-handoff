"""Construct one final-test config only after the reviewed completion/rubric gates."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.configure import base,add_codes
from baseline_quality_cost.final_test_scoring import validate_requirements

def engine_template():
    cfg=base()
    add_codes(cfg,['artifacts.py','training_adapters.py','observed_job.py','locations.py','provenance.py','serving.py',
        'cost_work.py','final_test_generate.py','final_test_scoring.py','final_test_freeze.py','final_test_gate.py','final_test_rubric.py',
        'participants.py','analyse.py','quality_proof.py','final_test_configure.py','configure.py','cost_summary.py',
        'export_report.py','human_validation.py','cost_descriptives.py',
        'scripts/lazy_accuracy_selection.py'])
    original=c.load(c.D/'control/lazy-config.json')
    for name,digest in original['code_pins'].items():
        c.require(c.sha(c.path(name))==digest,'Original direct-reader source drift: '+name)
        cfg['code_pins'][name]=digest
    return cfg

def configure(identifier):
    release_path=c.C/'control/FINAL-TEST-RELEASE.json'
    c.require(c.path(release_path).exists(),'Final test remains closed: reviewed release absent')
    release_ref=c.ref(release_path);release=c.load(release_path)
    c.require(release['status']=='methods_replicas_and_analysis_frozen' and release['no_further_training_or_selection'],
        'Final release incomplete')
    analysis=c.load(release['analysis_freeze']['path']);cfg=engine_template()
    c.require(cfg['code_pins']==analysis['test_engine_code_pins'] and cfg['input_pins']==analysis['input_pins'],'Final engine differs from frozen analysis')
    participants=c.load(release['participants']['path'])['participants'];matches=[p for p in participants if p['id']==identifier]
    c.require(len(matches)==1,'Method is outside final frozen list')
    source_path=c.C/'test-eval/SOURCE-ACCEPTANCE.json';source=c.load(source_path)
    c.require(source['release']==release_ref and source['status']=='source_only_extraction_complete_not_evaluated','Source extraction not accepted')
    requirements=c.ref(c.C/'test-eval/REQUIREMENTS.json')
    validate_requirements(source['source_only'],requirements)
    from baseline_quality_cost.final_test_rubric import FREEZE,validate
    rubric_freeze=c.ref(FREEZE);validate(rubric_freeze,release_ref,source['source_only'],requirements)
    job='final-test-'+identifier.replace('@','-step')
    c.require(all(t.isalnum() or t in '-_' for t in job),'Invalid final-test job identity')
    cfg.update(job=job,attempt='v1',entrypoint='scripts/baseline_quality_cost/final_test_generate.py',wall_seconds=7200,
        participant=matches[0],participant_manifest=release['participants'],test_release=release_ref,
        source_acceptance=c.ref(source_path),test_access=source['access_receipt'],
        test_source=source['tokenized_source_questions'],source_only=source['source_only'],test_requirements=requirements,rubric_freeze=rubric_freeze)
    destination=c.C/'control'/f'{job}--v1.json'
    c.require(not c.path(destination).exists(),'Final job config immutable')
    c.write(c.path(destination),cfg);return c.ref(destination)

def main():
    p=argparse.ArgumentParser();p.add_argument('--id',required=True);a=p.parse_args()
    print(json.dumps(configure(a.id)))
if __name__=='__main__':main()

