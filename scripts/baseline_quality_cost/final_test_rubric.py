"""One source-only rubric freeze and one nonretryable attempt per test method."""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.final_test_scoring import checked,validate_requirements,ELIGIBILITY_POLICY
FREEZE=c.C/'test-eval/RUBRIC-FREEZE.json'
SOURCE=c.C/'test-eval/SOURCE-ACCEPTANCE.json'
REQUIREMENTS=c.C/'test-eval/REQUIREMENTS.json'

def freeze():
    c.require(not c.path(FREEZE).exists(),'Test rubric freeze already exists')
    lock=c.path('results/handoff/.compute.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for folder in c.path(c.C/'jobs').glob('final-test-*'):
            c.require(False,'A test attempt exists before canonical rubric freeze')
        for path in c.path(c.C/'control/jobs').glob('final-test-*.json'):
            c.require(False,'A test controller exists before canonical rubric freeze')
        source=c.load(SOURCE);release=c.load(source['release']['path'])
        c.require(source['status']=='source_only_extraction_complete_not_evaluated' and
            source['release']==c.ref(c.C/'control/FINAL-TEST-RELEASE.json'),'Rubric source release differs')
        analysis=checked(release['analysis_freeze'])
        c.require(analysis['eligibility_policy']==ELIGIBILITY_POLICY,'Eligibility policy changed after release')
        cases,reqs,eligible=validate_requirements(source['source_only'],c.ref(REQUIREMENTS))
        rubric=c.load(REQUIREMENTS)
        value={'schema_version':1,'status':'source_only_rubric_frozen_before_all_candidates','frozen_at':c.utc(),
            'test_release':source['release'],'source_acceptance':c.ref(SOURCE),'source_only':source['source_only'],
            'requirements':c.ref(REQUIREMENTS),'eligibility_policy':ELIGIBILITY_POLICY,
            'author_id':rubric['author_id'],'audit':rubric['audit'],'eligible_questions':len(eligible),
            'excluded_questions':len(cases)-len(eligible),'per_participant_retry_policy':'One canonical v1 attempt; partial/failed attempts preserved and never automatically rerun'}
        from lazy_accuracy_selection import write_json
        write_json(c.path(FREEZE),value);return c.ref(FREEZE)

def validate(reference,release,source_only,requirements):
    c.require(reference==c.ref(FREEZE),'Noncanonical final rubric freeze')
    value=checked(reference);checked(value['requirements']);checked(value['source_acceptance'])
    c.require(value['status']=='source_only_rubric_frozen_before_all_candidates' and
        value['test_release']==release and value['source_only']==source_only and value['requirements']==requirements and
        value['eligibility_policy']==ELIGIBILITY_POLICY,'Final participant uses another rubric/eligibility freeze')
    return value

def reserve_participant(job):
    cfg=job.cfg;spec=cfg['participant']
    c.require(cfg['job']=='final-test-'+spec['id'].replace('@','-step') and cfg['attempt']=='v1',
              'Final-test method requires its one canonical v1 attempt')
    key=hashlib.sha256(spec['id'].encode()).hexdigest()
    path=c.path(c.C/'test-eval/participant-access'/f'{key}.json');path.parent.mkdir(parents=True,exist_ok=True)
    value={'status':'reserved_no_automatic_retry','participant':spec,'job':cfg['job'],'attempt':'v1',
        'config_sha256':job.digest,'rubric_freeze':cfg['rubric_freeze'],'reserved_at':c.utc()}
    with path.open('x') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return {'path':str(path.relative_to(c.ROOT)),'sha256':c.sha(path)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');a=p.parse_args()
    c.require(a.freeze,'Explicit source-only rubric freeze required');print(json.dumps(freeze()))
if __name__=='__main__':main()

