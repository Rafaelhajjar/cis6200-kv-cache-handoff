from pathlib import Path
import sys,pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_quality_cost import common as c
from baseline_quality_cost.locations import internal_ref,internal_load

def test_internal_paths_keep_public_and_protected_guards(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);safe=tmp_path/'safe.json';safe.write_text('{"proof":1}')
    assert internal_load(safe)=={'proof':1} and internal_ref(safe)==c.ref('safe.json')
    with pytest.raises(ValueError,match='project-relative'):c.load(safe)
    def forbidden(*unused):raise AssertionError('Protected payload was hashed')
    monkeypatch.setattr(c,'sha',forbidden)
    for blocked in (tmp_path/'sealed/test.jsonl',tmp_path/'protected/test.jsonl',tmp_path/'data/processed/handoff/repliqa.jsonl',tmp_path.parent/'outside.json'):
        with pytest.raises(ValueError):internal_ref(blocked)
