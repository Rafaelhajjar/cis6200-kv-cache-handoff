"""Reconstruct existing training exposure and freeze source-only cost selection."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c

def main():
    data,guard,model=c.inputs();train=data['train'];dev=data['dev'];index={r['example_id']:r for r in train}
    old=c.load(c.OLD_WARMUP/'executed-schedule.json')
    current=c.load(c.D/'jobs-v2/lazy_kd/schedule.json')
    c.require(len(old)==len(current)==720,'Expected both historical720 schedules')
    olddocs={r['document_id'] for r in old};oldrows=[r for r in train if r['document_id'] in olddocs]
    c.require(len(olddocs)==64 and len(oldrows)==242,'Retained old training cohort differs')
    for row in old:
        c.require(row['example_id'] in index and row['gold_ids']==index[row['example_id']]['gold_ids'],
                  'Historical warmup labels are not exact current training labels')
    def describe(ids):
        rows=[index[x] for x in ids]
        return {'updates':len(rows),'scored_answer_eos_positions':sum(len(r['gold_ids']) for r in rows),
                'unique_questions':len({r['example_id'] for r in rows}),
                'unique_documents':len({r['document_id'] for r in rows}),
                'document_exposures':dict(Counter(r['document_id'] for r in rows))}
    oldids=[r['example_id'] for r in old];mainids=[r['example_id'] for r in current]
    schedules={}
    for seed in (62002911,62003012,62003013):
        warm=oldids[:240] if seed==62002911 else [r['example_id'] for r in c.original.document_order(oldrows,240,seed)]
        full=mainids if seed==62002911 else [r['example_id'] for r in c.original.document_order(train,720,seed)]
        schedules[str(seed)]={'warmup':warm,'main':full,'exposure':{'warmup':describe(warm),'main':describe(full)}}
    c.require(describe(mainids)['scored_answer_eos_positions']==13299,'Current exposure identity changed')
    bydoc=defaultdict(list)
    for row in dev:bydoc[row['document_id']].append(row)
    eligible=sorted((v for v in bydoc.values() if len(v)>=4),key=lambda rows:(len(rows[0]['prefix_ids']),rows[0]['document_id']))
    c.require(len(eligible)>=8,'Need eight four-question cost documents')
    selected=[eligible[round(i*(len(eligible)-1)/7)] for i in range(8)]
    panel=[{'document_id':rs[0]['document_id'],'prefix_tokens':len(rs[0]['prefix_ids']),
            'question_ids':[r['example_id'] for r in sorted(rs,key=lambda r:r['example_id'])[:4]]} for rs in selected]
    out=c.C/'control'
    c.require(not c.path(out/'SCHEDULES.json').exists(),'Preparation cannot overwrite frozen schedules')
    c.write(c.path(out/'SCHEDULES.json'),{'schema_version':1,'seeds':schedules,'training':c.ref(guard['allowed']['train']['path']),
      'historical_warmup_schedule':c.ref(c.OLD_WARMUP/'executed-schedule.json'),
      'historical_main_schedule':c.ref(c.D/'jobs-v2/lazy_kd/schedule.json')})
    c.write(c.path(out/'COST-PANEL.json'),{'schema_version':1,'selection':'Source-ID/question-count/length only; eight evenly spaced eligible length ranks',
      'documents':panel,'controlled_repetitions':4,'natural_repetitions':2,'questions_per_document':[1,4],
      'history_source':'Saved guarded development gold IDs; sequential token replay, no parallel prefill substitution',
      'order_seed':62003021,'development':c.ref(guard['allowed']['dev']['path']),'candidate_outputs_read':False})
    ledger={'status':'exact_weight_lineage_exposure_reconstructed','created_at':c.utc(),
      'training_questions':len(train),'training_documents':len({r['document_id'] for r in train}),
      'selected_old_warmup':describe(oldids[:240]),'full_old_search_fit':describe(oldids),'new_main':describe(mainids),
      'selected_weight_qa_lineage':describe(oldids[:240]+mainids),
      'prior_cache_fit':'24FineWeb articles/6144positions; pseudoinverse expert init and200MSEminibatches/layer; not QA exposure',
      'interpretation':'960weight-affectingQAupdates; full acquisition/search cost exceeds that; prior tuning not matched or erased',
      'protected_test_payload_opened':False,'schedules':c.ref(out/'SCHEDULES.json'),'cost_panel':c.ref(out/'COST-PANEL.json')}
    c.write(c.path(c.P/'TRAINING-LINEAGE.json'),ledger)
    print(json.dumps({k:v for k,v in ledger.items() if k not in ('selected_old_warmup','full_old_search_fit','new_main','selected_weight_qa_lineage')}))
    print(json.dumps({k:{a:b for a,b in v.items() if a!='document_exposures'} for k,v in ledger.items() if isinstance(v,dict) and 'updates' in v}))

if __name__=='__main__':main()
