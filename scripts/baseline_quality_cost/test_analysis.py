"""Equal-document scoring and uncertainty are distinct from hallucination."""
from pathlib import Path
from fractions import Fraction
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost.analyse import summarize

def test_equal_document_metric_and_explicit_failure_counts():
    cases={q:{'document_id':'a' if q!='q4' else 'b'} for q in ('q1','q2','q3','q4')}
    flags=[(True,True,True),(True,False,True),(False,False,False),(True,True,True)]
    records=[{'candidate_id':q,'assessable':a,'complete':b,'supported':d,
              'wrong_or_unsupported_claims':[],'missing_requirement_ids':[] if b else ['r']} for q,(a,b,d) in zip(cases,flags)]
    join={'crosswalk':[{'checkpoint_key':'m@0','case_id':q,'candidate_id':q} for q in cases]}
    manifests={'m@0':{'records':[{'case_id':q,'token_ids':[151645]} for q in cases]}}
    summaries,questions,exact=summarize(join,cases,manifests,[{'records':records},{'records':records}])
    assert exact['m@0']==Fraction(2,3) and summaries[0]['question_numerator']==2
    assert summaries[0]['uncertain_questions']==1 and summaries[0]['incomplete_questions']==1
    assert summaries[0]['explicit_wrong_or_unsupported_claim_questions']==0
