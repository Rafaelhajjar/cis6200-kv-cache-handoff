"""Human packets cannot silently omit a frozen method."""
import copy,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c,final_test_scoring as f,human_validation as human
from baseline_quality_cost.test_final_test_scoring import fake_study
import lazy_accuracy_selection as score

def test_final_human_packet_requires_complete_methods_and_case_crosswalk(fake_study):
    x=fake_study
    x['put'](c.C/'control/HUMAN-VALIDATION-POLICY.json',{'seed':62003033,'primary_random_documents':8,
        'supplementary_disagreement_cases':4,'all_frozen_final_participants':True})
    packed=f.pack(x['manifests'],str(c.C/'human-fixture/grades'))
    join=score.read_sealed(c.path(packed['join']['path']))
    result=human.create(packed['join']['path'],str(c.C/'human-fixture/valid'))
    assert result['scope']=='all_frozen_final_participants'
    assert result['primary_source_selected_questions']==8
    assert result['method_cases']=={'lazy_kd@720':8,'native_B@0':8}
    bad=copy.deepcopy(join);bad['generations'].pop()
    path=c.C/'human-fixture/incomplete-methods.json';c.write(c.path(path),score.sealed(bad))
    with pytest.raises(ValueError,match='omits/duplicates'):human.create(str(path),str(c.C/'human-fixture/rejected'))
    assert not c.path(c.C/'human-fixture/rejected').exists()
    bad=copy.deepcopy(join);bad['crosswalk'].pop()
    path=c.C/'human-fixture/incomplete-cases.json';c.write(c.path(path),score.sealed(bad))
    with pytest.raises(ValueError,match='crosswalk is incomplete'):human.create(str(path),str(c.C/'human-fixture/rejected2'))

