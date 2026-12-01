"""Freeze QA method/seed/checkpoint identities before new candidate generation."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c

def main():
    import lazy_accuracy_selection as scoring
    old=c.load(c.D/'control/lazy-selection-registration.json');registration={k:old[k] for k in
        ('schema_version','development_case_ids','protected_case_ids','protected_document_ids','max_new_tokens','prompt_sha256')}
    checkpoints=[];catalog=[]
    for family,rates in [('kv_lingo',[.0003,.001]),('dense_qa',[.00003,.0001]),('cachelink',[.00003,.0001])]:
        for seed in (62002911,62003012,62003013):
            warm=f'{family}-s{seed}-warm'
            for step in (0,240):
                checkpoints.append({'trial_id':warm,'method':family,'step':step,'selectable':seed==62002911})
            catalog.append({'family':family,'seed':seed,'phase':'warmup','checkpoint_name':warm,'learning_rate':.001 if family=='kv_lingo' else .0001,'phase_steps':240})
            for label,rate in zip(('a','b'),rates):
                name=f'{family}-s{seed}-{label}'
                for step in (600,960):
                    checkpoints.append({'trial_id':name,'method':family,'step':step,'selectable':seed==62002911})
                catalog.append({'family':family,'seed':seed,'phase':'main','recipe':label,'checkpoint_name':name,
                                'learning_rate':rate,'phase_steps':720,'warmup_name':warm})
    for family in ('cfm','cachebridge'):
        for k in (2,8):checkpoints.append({'trial_id':f'{family}{k}','method':family,'step':0,'selectable':True})
    for name in ('native_A','native_B','lazy_kd','lazy_gold'):
        checkpoints.append({'trial_id':name,'method':name,'step':720 if name.startswith('lazy_') else 0,'selectable':False})
    registration.update(steps=[0,240,600,720,960],methods=['kv_lingo','dense_qa','cachelink','cfm','cachebridge','native_A','native_B','lazy_kd','lazy_gold'],
        baseline_checkpoint={'trial_id':'lazy_kd','step':720},eligible_checkpoints=checkpoints,
        family_selection='Select separately per challenger family from seed62002911 only; exact equal-doc fraction, earlier cumulative step, lexical trial ID. Replicas never selected.',
        selection_reviewers='Two independent model reviewers, human validation pending',frozen_at=c.utc(),
        method_cards=c.ref(c.P/'METHODS-V2.json'))
    path=c.C/'control/QA-REGISTRATION.json';c.require(not c.path(path).exists(),'Immutable registration exists')
    c.write(c.path(path),registration);c.write(c.path(c.C/'control/TRAINING-CATALOG.json'),{'schema':1,'entries':catalog,
        'firstseed_order':'First complete recipea for everyfamily, then recipeb for everyfamily; sharedwarmups. Replicas only frozen winners.',
        'replica_horizon_rule':'Stop at frozen firstseed winner horizon, preserving original per-phase LR schedule'})
    scoring.validate_inputs(str(path),str(c.D/'data/dev-source-only.json'),str(c.D/'control/REQUIREMENTS.json'),c.ROOT)
    print(json.dumps(c.ref(path)))

if __name__=='__main__':main()
