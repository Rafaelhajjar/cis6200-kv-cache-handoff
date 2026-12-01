"""Canonical pre-test completion graph. This module never opens test payloads."""
from pathlib import Path
from datetime import datetime
import argparse,json,subprocess,sys,tempfile,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_load
CORE=c.C/'control/CORE-IDENTITY.json'
PRIMARY_CONTRAST_POLICY={'reference':'lazy_kd@720','challenger_families':['kv_lingo','dense_qa','cachelink'],
    'family_effect':'Equal mean over all frozen saved training seeds minus the single fixed lazy incumbent; deterministic initializers count once',
    'secondary':'Each saved seed, selected CFM/CacheBridge, native references and fixed lazyGold versus fixed lazyKD',
    'seed_reporting':'Every saved seed, mean, sample standard deviation and range; deterministic function aliases have no empirical training-seed spread',
    'uncertainty':'Paired document bootstrap conditional on fitted systems; no claim to cover training-seed or judge uncertainty',
    'multiplicity':'Unadjusted intervals, with all prespecified comparisons retained; no significance-based selection'}
FINAL_PARTICIPANTS=c.C/'control/FINAL-TEST-PARTICIPANTS.json'
GRAPH_PATHS={
    'core_identity':CORE,'participants':FINAL_PARTICIPANTS,'screen_freeze':c.C/'selections/SCREEN-FREEZE.json',
    'replication_acceptance':c.C/'control/REPLICATION-ACCEPTANCE.json','cost_acceptance':c.C/'control/COST-ACCEPTANCE.json',
    'analysis_freeze':c.C/'control/ANALYSIS-FREEZE.json',
    'independent_acceptance':c.P/'FINAL-TEST-INDEPENDENT-ACCEPTANCE.json'}

def checked(ref):
    c.require(set(ref)=={'path','sha256'} and c.sha(c.path(ref['path']))==ref['sha256'],'Completion graph reference changed')
    return c.load(ref['path'])

def recheck_cost_report(report,analysis_ref):
    reviewed=checked(analysis_ref)
    c.require(report['analysis_code']==reviewed['code'] and c.ref('scripts/baseline_quality_cost/cost_summary.py')==reviewed['code'],
              'Cost report code differs from independently reviewed frozen analysis')
    # Reuse the COMPLETE original matrix validator and arithmetic. No models
    # are loaded; temporary derived output is compared then removed.
    with tempfile.TemporaryDirectory(prefix='.pretest-cost-',dir=c.path(c.C/'control')) as folder:
        out=str((Path(folder)/'recomputed.json').relative_to(c.ROOT))
        argv=[str(c.ROOT/'.venv/bin/python'),str(c.ROOT/'scripts/baseline_quality_cost/cost_summary.py')]
        for job in report['parts']:argv+=['--job',job]
        argv+=['--standalone-job',report['standalone_B_job'],'--quality',report['quality']['path'],'--out',out]
        deadline=datetime.fromisoformat(c.load(c.C/'control/RESOURCES-V2.json')['deadline_utc']).timestamp()
        remaining=deadline-time.time()-5;c.require(remaining>0,'Original campaign deadline exhausted before cost recheck')
        started=time.monotonic();result=subprocess.run(argv,cwd=c.ROOT,text=True,capture_output=True,timeout=min(900,remaining))
        c.require(result.returncode==0,'Full cost-matrix revalidation failed: '+result.stderr[-2000:])
        c.require(c.load(out)==report,'Cost report differs from full frozen validator recomputation')
        return {'status':'full_original_cost_validator_recomputed_equal','elapsed_seconds':time.monotonic()-started,
            'analysis_code':reviewed['code'],'stdout':result.stdout.strip()}

def core():
    refs={name:c.ref(path) for name,path in {
        'methods':c.P/'METHODS-V2.json','registration':c.C/'control/QA-REGISTRATION.json',
        'catalog':c.C/'control/TRAINING-CATALOG.json','schedules':c.C/'control/SCHEDULES.json',
        'resources':c.C/'control/RESOURCES-V2.json','analysis_protocol':c.C/'control/ANALYSIS-PROTOCOL-V2.json',
        'cost_protocol':c.C/'control/COST-PROTOCOL-V3.json','cost_analysis':c.C/'control/COST-ANALYSIS.json',
        'cost_panel':c.C/'control/COST-PANEL.json','fixed_generations':c.C/'control/FIXED-GENERATIONS.json',
        'split_manifest':c.D/'data/SPLIT-MANIFEST.json','guard':c.D/'data/TRAINER-GUARD.json',
        'model_config':c.MODEL_CONFIG}.items()}
    cfg=c.load(c.C/'control/FEATURES-CONFIG.json')
    return {'schema_version':1,'campaign':str(c.C),'refs':refs,'input_pins':cfg['input_pins'],
        'model_parameter_buffer_hashes':list(c.original.FROZEN_MODEL_STATE_HASHES),
        'seeds':[62002911,62003012,62003013],'prompt':cfg['input_pins']['prompt'],'max_new_tokens':64,'stop_ids':sorted(c.EOS),
        'generation':'greedy non-thinking; FP32 MPS SDPA; document-only source; raw-method last-prefix holdback once',
        'primary_metric':'MODEL-JUDGED joint complete-and-source-supported binary QA; equal-document mean',
        'bootstrap':{'draws':20000,'seed':62003001,'unit':'document','interval':'95 percent percentile'},
        'deadline_utc':c.load(refs['resources']['path'])['deadline_utc'],
        'sealed_test_identity':c.load(refs['split_manifest']['path'])['files']['sealed_test'],
        'lazy_retrained':False,'human_reviewed':False}

def create_core():
    c.require(not c.path(CORE).exists(),'Core identity is immutable');c.write(c.path(CORE),core());return c.ref(CORE)

def validate_screen(screen_ref):
    from baseline_quality_cost.analyse import validate,summarize
    from fractions import Fraction
    import lazy_accuracy_selection as score
    screen=checked(screen_ref);c.require(screen['status']=='firstseed_screen_frozen','Screen incomplete')
    analysis=score.read_sealed(c.path(screen['analysis']['path']))
    c.require(c.sha(c.path(screen['analysis']['path']))==screen['analysis']['sha256'],'Screen analysis changed')
    join,registration,cases,expected,manifests,books=validate(analysis['join']['path'],[r['path'] for r in analysis['gradebooks']])
    summaries,questions,exact=summarize(join,cases,manifests,books)
    c.require(analysis['summaries']==summaries and analysis['questions']==questions,'Screen quality no longer matches sealed judgments')
    required={k:v for k,v in expected.items() if v['selectable']}
    c.require(len(required)==22 and set(required)<=set(manifests),'Firstseed screen incomplete')
    refs=[c.ref(c.C/'selections'/f'{family}.json') for family in ('kv_lingo','dense_qa','cachelink','cfm','cachebridge')]
    c.require(screen['families']==refs,'Family freeze identity changed')
    for ref in refs:
        selection=checked(ref);items=[(key,v) for key,v in required.items() if v['method']==selection['family']]
        key,point=min(items,key=lambda p:(-exact[p[0]],p[1]['step'],p[1]['trial_id']))
        c.require(selection['status']=='frozen_before_replication' and selection['checkpoint_key']==key and
            selection['checkpoint']==manifests[key]['checkpoint'] and selection['analysis']==screen['analysis'] and
            selection['metric_exact']==[exact[key].numerator,exact[key].denominator],'Frozen family choice differs from preregistered QA rule')
    return screen

def validate_completion_graph(value):
    refs={name:value[name] for name in GRAPH_PATHS}
    for name,path in GRAPH_PATHS.items():
        c.require(refs[name]==c.ref(path),'Noncanonical completion prerequisite: '+name)
    identity=checked(refs['core_identity'])
    c.require(identity==core(),'Core experiment identity drifted')
    screen=validate_screen(refs['screen_freeze'])
    from baseline_quality_cost.participants import expected_participants
    participants=checked(refs['participants'])
    expected,deterministic,screen_ref,selections=expected_participants('final-test')
    c.require(participants['status']=='participants_frozen' and participants['stage']=='final-test' and
        participants['core_identity']==refs['core_identity'] and participants['screen_freeze']==screen_ref==refs['screen_freeze'] and
        participants['family_selections']==selections and participants['participants']==expected and
        participants['deterministic_zero_update_replica_references']==deterministic,'Final participants omit/change frozen selected methods/seeds')
    objects={name:checked(refs[name]) for name in ('replication_acceptance','cost_acceptance','analysis_freeze','independent_acceptance')}
    statuses={'replication_acceptance':'replication_complete','cost_acceptance':'all_required_development_costs_complete',
        'analysis_freeze':'analysis_and_engine_frozen','independent_acceptance':'accepted_for_one_shot_test'}
    for name,obj in objects.items():
        c.require(obj['status']==statuses[name] and all(obj[key]==refs[key] for key in ('core_identity','screen_freeze','participants')),
            'Completion prerequisite belongs to another study/selection/participant set: '+name)
    for name in ('analysis_freeze','independent_acceptance'):
        c.require(all(objects[name][key]==refs[key] for key in ('replication_acceptance','cost_acceptance')),
            'Final analysis/independent acceptance omits actual replicas or costs')
    independent=objects['independent_acceptance']
    c.require(independent['analysis_freeze']==refs['analysis_freeze'] and independent['reviewer_id'] and
        independent['reviewer_id']!='baseline-quality-cost-root-20261130','Independent acceptance must pin final analysis/engine')
    analysis=objects['analysis_freeze']
    maintenance=c.C/'control/TRAINING-MEMORY-MAINTENANCE.json'
    if c.path(maintenance).exists():
        c.require(analysis['training_memory_maintenance']==c.ref(maintenance),'Final analysis must retain actual training-resource maintenance history')
    from baseline_quality_cost.final_test_configure import engine_template
    from baseline_quality_cost.final_test_scoring import ELIGIBILITY_POLICY
    c.require(analysis['input_pins']==identity['input_pins'] and analysis['max_new_tokens']==64 and
        analysis['stop_ids']==sorted(c.EOS) and analysis['primary_metric']==identity['primary_metric'] and
        analysis['bootstrap']==identity['bootstrap'] and analysis['test_engine_code_pins']==engine_template()['code_pins'] and
        analysis['eligibility_policy']==ELIGIBILITY_POLICY and
        analysis['primary_contrast_policy']==PRIMARY_CONTRAST_POLICY and
        analysis['human_validation_policy']==c.ref(c.C/'control/HUMAN-VALIDATION-POLICY.json') and
        analysis['no_post_test_selection_or_training'] is True and analysis['human_validation_status']=='pending',
        'Frozen final-test analysis differs from preregistered metric/runtime')
    for name,digest in analysis['test_engine_code_pins'].items():
        c.require(c.sha(c.path(name))==digest,'Frozen final-test executable changed: '+name)
    replica=objects['replication_acceptance']
    c.require(replica['seeds']==identity['seeds'] and replica['deterministic_zero_update_replica_references']==deterministic,
        'Replication acceptance changes seed policy')
    import lazy_accuracy_selection as score
    from baseline_quality_cost.analyse import validate,summarize
    qa=score.read_sealed(c.path(replica['quality_analysis']['path']))
    c.require(c.sha(c.path(replica['quality_analysis']['path']))==replica['quality_analysis']['sha256'],'Replica quality analysis changed')
    joined,registration,cases,registered,manifests,books=validate(qa['join']['path'],[r['path'] for r in qa['gradebooks']])
    rebuilt,questions,_=summarize(joined,cases,manifests,books)
    c.require(qa['summaries']==rebuilt and qa['questions']==questions,'Replica QA differs from original sealed grades')
    for spec in expected:c.require(spec['id'] in manifests and manifests[spec['id']]['checkpoint']==spec['checkpoint'],
        'Missing accepted same-checkpoint replica/native/fixed development QA')
    cost=objects['cost_acceptance'];c.require(len(cost['reports'])==2,'Firstseed and replica cost reports both required')
    from baseline_quality_cost.cost_summary import accepted
    required_cost={}
    for stage in ('firstseed','replicas'):
        members,_,_,_=expected_participants(stage)
        required_cost[stage]={s['id']:s['checkpoint'] for s in members}
    seen=set();rechecks=[]
    for item in cost['reports']:
        stage=item['stage'];c.require(stage in required_cost and stage not in seen,'Cost report stage missing/duplicated');seen.add(stage)
        report=checked(item['report'])
        c.require(report['status']=='accepted_full_development_cost_matrix' and report['global_blocks']==128 and
            report['cost_protocol']==identity['refs']['cost_protocol'] and
            report['analysis_code']==c.ref('scripts/baseline_quality_cost/cost_summary.py'),'Cost matrix/protocol/analysis incomplete')
        actual={}
        for job in report['parts']:
            cfg,summary=accepted(job)
            auxiliary=cost['auxiliary_warmups'][job]
            c.require(auxiliary['observations']['path']==str(c.C/'jobs'/job/'v1/warmups.json') and
                auxiliary['terminal_summary']==c.ref(c.C/'jobs'/job/'v1/summary.json'),'Cost auxiliary observations belong to another job')
            checked(auxiliary['observations'])
            c.require(cfg['cost_protocol']==identity['refs']['cost_protocol'] and cfg['cost_panel']==identity['refs']['cost_panel'],
                'Cost job uses different frozen protocol/panel')
            spec={s['id']:s['checkpoint'] for s in cfg['participants']}
            if actual:c.require(actual==spec,'Cost parts have different participants')
            actual=spec
        c.require(actual==required_cost[stage],'Cost matrix omits a required same-checkpoint seed/width/control')
        accepted(report['standalone_B_job'])
        for raw in report['raw_blocks']:checked(raw)
        rechecks.append({'stage':stage,**recheck_cost_report(report,identity['refs']['cost_analysis'])})
    identity={**identity,'actual_preopen_cost_rechecks':rechecks}
    return identity

def main():
    p=argparse.ArgumentParser();p.add_argument('--create-core',action='store_true');a=p.parse_args()
    c.require(a.create_core,'Only explicit immutable core creation is supported here')
    print(json.dumps(create_core()))
if __name__=='__main__':main()

