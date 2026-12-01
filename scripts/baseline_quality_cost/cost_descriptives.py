"""Descriptive latency quantiles alongside, without replacing, paired doc means."""
from collections import defaultdict
from pathlib import Path
import argparse,json,math,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c

def summarize(reference,out):
    import numpy as np
    c.require(c.sha(c.path(reference['path']))==reference['sha256'],'Cost report changed')
    report=c.load(reference['path']);c.require(report['status']=='accepted_full_development_cost_matrix','Full cost matrix not accepted')
    observations=defaultdict(list);valid=set();invalid=0
    metrics=('switch_to_first_token_seconds','answer_token_complete_seconds','question_token_complete_seconds','decode_seconds_per_transition')
    for ref in report['raw_blocks']:
        c.require(c.sha(c.path(ref['path']))==ref['sha256'],'Raw cost block changed')
        block=c.load(ref['path'])
        if not block['valid_environment']:invalid+=1;continue
        c.require(block['block'] not in valid,'More than one accepted attempt for a paired block');valid.add(block['block'])
        for item in block['measurements']:
            mode=block['mode'];n=block['questions'] if mode=='controlled' else 'all'
            key=(mode,item['boundary'],n,item['method_id'])
            for row in item['records']:
                observations[key].append({**{k:row[k] for k in metrics},
                    'case_id':row['case_id'],'document_id':row['document_id'],'repetition':block['rep'],
                    'subsequent_token_transitions':row['subsequent_token_transitions']})
    c.require(valid==set(range(128)),'Complete128 valid paired blocks required')
    summaries=[]
    for key,rows in sorted(observations.items(),key=lambda v:str(v[0])):
        stats={}
        for metric in metrics:
            values=[r[metric] for r in rows if r[metric] is not None]
            c.require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in values),'Invalid descriptive latency')
            stats[metric]={'observations':len(values),'excluded_unavailable':len(rows)-len(values),
                'median':None if not values else float(np.quantile(values,.5)),
                'p90':None if not values else float(np.quantile(values,.9)),
                'p95':None if not values else float(np.quantile(values,.95))}
        corresponding=[s for s in report['summaries'] if (s['mode'],s['boundary'],s['questions_per_document'],s['method_id'])==key]
        c.require(len(corresponding)==1,'Descriptive/source stratum identity missing')
        ordinary=corresponding[0]['ordinary_A_cache_applicable']
        summaries.append(dict(zip(('mode','boundary','questions_per_document','method_id'),key))|
            {'request_observations':len(rows),'distinct_questions':len({r['case_id'] for r in rows}),
             'distinct_documents':len({r['document_id'] for r in rows}),'metrics':stats,
             'ordinary_A_cache_applicable':ordinary,
             'required_source_representation':'raw pre-key-norm A keys plus values' if not ordinary else
                'B receives original document text; no A cache used' if key[3].startswith('native_B@') else 'ordinary A cache',
             'question_clock_scope':'First unprepared question may include queued preparation; the interval is not isolated B-only compute',
             'first_request_prep_scope':'Prepared-state excludes paid setup; required-source/full-pipeline charge unpaid setup to the first question'})
    value={'status':'descriptive_request_latency_distributions','source_cost_report':reference,'summaries':summaries,
        'scope':'Request-observation empirical quantiles including every prescribed valid repetition; repeated questions are dependent; not confidence intervals',
        'weighting':'Request-weighted descriptive quantiles. Primary means and contrasts remain equal-document summaries in the source report.',
        'one_token_answers':'Unavailable decode rates excluded and counted explicitly; never replaced with zero',
        'invalid_attempts_preserved':invalid,'primary_aggregation_unchanged':True}
    c.require(not c.path(out).exists(),'Immutable descriptive report exists');c.write(c.path(out),value);return c.ref(out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cost-report',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    print(json.dumps(summarize(c.ref(a.cost_report),a.out)))
if __name__=='__main__':main()

