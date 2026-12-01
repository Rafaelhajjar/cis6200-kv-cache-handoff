"""AST/JSON-only checks; never import Torch, model code, or either evaluator."""
import argparse
import ast
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[2]
PARENT=ROOT/'scripts/evaluate_autoresearch_multifact.py'
NEW=ROOT/'scripts/evaluate_autoresearch_natural_multifact.py'
PARENT_SHA='26038207b64c0150d3f55c8077af6315a896141614813fd73d4596d2edb5dbd5'
MANIFEST_SHA='c0045a8b4103be7fc910fb71d3fbec38ed8bcfe30636a953b767472077d7eed7'
MANIFEST=ROOT/'results/autoresearch/20261128-qa-interface/multifact-data/examples.jsonl'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def tree():return ast.parse(NEW.read_text())


def functions(*names):
    namespace=dict(Path=Path,json=json,hashlib=hashlib,defaultdict=defaultdict)
    nodes=[node for node in tree().body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(NEW),'exec'),namespace)
    return namespace


def parser_only(monkeypatch,*args):
    """Execute exactly the parser block, stop before execution-dependency imports."""
    main=next(node for node in tree().body if isinstance(node,ast.FunctionDef) and node.name=='main')
    boundary=next(i for i,node in enumerate(main.body) if isinstance(node,(ast.Import,ast.ImportFrom)))
    monkeypatch.setattr(sys,'argv',[str(NEW),*args])
    namespace=dict(argparse=argparse,re=re,__doc__='CPU parser test',DEFAULT_MANIFEST=str(MANIFEST.relative_to(ROOT)))
    exec(compile(ast.Module(body=main.body[:boundary],type_ignores=[]),str(NEW),'exec'),namespace)
    return namespace['args']


def test_frozen_parent_and_exact_five_substitution_copy():
    assert sha(PARENT)==PARENT_SHA
    text=NEW.read_text()
    reverse=[
        ('MAX_NEW_TOKENS=64\nFROZEN_PARENT_SHA256="'+PARENT_SHA+'"\nFROZEN_MANIFEST_SHA256="'+MANIFEST_SHA+'"\n','MAX_NEW_TOKENS=64\n'),
        ('choices=("lazy_short","lazy_mixed","dense_mixed","lazy_natural","dense_natural")','choices=("lazy_short","lazy_mixed","dense_mixed")'),
        ('    manifest=ROOT/args.manifest\n    if digest_file(ROOT/"scripts/evaluate_autoresearch_multifact.py")!=FROZEN_PARENT_SHA256:\n        raise RuntimeError("Frozen parent evaluator changed")\n    if digest_file(manifest)!=FROZEN_MANIFEST_SHA256:\n        raise RuntimeError("Expected the exact frozen 48-row multifactual diagnostic")\n','    manifest=ROOT/args.manifest\n'),
        ('/"multifact-natural-transfer-evaluation"/','/"multifact-evaluation"/'),
        ('code=[Path(__file__),ROOT/"scripts/evaluate_autoresearch_multifact.py",ROOT/"scripts/autoresearch_multifact_data.py",ROOT/"scripts/autoresearch_qa_data.py"]','code=[Path(__file__),ROOT/"scripts/autoresearch_multifact_data.py",ROOT/"scripts/autoresearch_qa_data.py"]'),
    ]
    for before,after in reverse:
        assert text.count(before)==1
        text=text.replace(before,after)
    assert text==PARENT.read_text()
    assert ast.dump(ast.parse(text))==ast.dump(ast.parse(PARENT.read_text()))


@pytest.mark.parametrize('arm',['lazy_short','lazy_mixed','dense_mixed','lazy_natural','dense_natural'])
def test_parser_accepts_preserved_and_natural_arms_without_execution_imports(monkeypatch,arm):
    parsed=parser_only(monkeypatch,'--config','unchanged-config.json','--arm',arm,'--tag','v1','--checkpoint','0')
    assert parsed.arm==arm and parsed.checkpoint=='0' and not parsed.native_controls
    assert parsed.manifest=='results/autoresearch/20261128-qa-interface/multifact-data/examples.jsonl'


def test_help_and_invalid_choices_stop_at_parser(monkeypatch,capsys):
    with pytest.raises(SystemExit) as caught:parser_only(monkeypatch,'--help')
    assert caught.value.code==0
    output=capsys.readouterr().out
    assert 'lazy_natural' in output and 'dense_natural' in output
    with pytest.raises(SystemExit) as caught:parser_only(monkeypatch,'--config','c','--arm','unknown')
    assert caught.value.code==2


@pytest.mark.parametrize('arm',['lazy_natural','dense_natural'])
def test_checkpoint_identity_final_best_and_initial_numeric_metadata(arm,tmp_path):
    f=functions('checkpoint_path','verify_checkpoint_metadata')
    config={'training':{'steps':720}};identity=dict(arm=arm,tag='v1',config=config)
    checkpoint=dict(identity=identity,step=720,state={'maps':'fixture, never loaded'})
    f['verify_checkpoint_metadata'](checkpoint,identity,arm,'v1',config,'final')
    checkpoint['step']=480
    f['verify_checkpoint_metadata'](checkpoint,identity,arm,'v1',config,'best')
    checkpoint['step']=0
    f['verify_checkpoint_metadata'](checkpoint,identity,arm,'v1',config,'0')
    assert f['checkpoint_path'](tmp_path,'0')==tmp_path/'checkpoints/step-000000.pt'
    assert f['checkpoint_path'](tmp_path,'best')==tmp_path/'best.pt'
    with pytest.raises(ValueError,match='fixed update'):f['verify_checkpoint_metadata'](checkpoint,identity,arm,'v1',config,'final')
    with pytest.raises(ValueError,match='Numerical'):f['verify_checkpoint_metadata'](checkpoint,identity,arm,'v1',config,'120')
    with pytest.raises(ValueError,match='arm/tag/config'):f['verify_checkpoint_metadata'](checkpoint,identity,arm,'different',config,'0')
    changed=copy.deepcopy(checkpoint);changed['identity']['arm']='other'
    with pytest.raises(ValueError,match='identities differ'):f['verify_checkpoint_metadata'](changed,identity,arm,'v1',config,'0')


def test_original_panel_exactly_48_rows_24_pairs_and_two_different_targets():
    assert sha(MANIFEST)==MANIFEST_SHA
    rows=[json.loads(line) for line in MANIFEST.read_text().splitlines() if line]
    assert len(rows)==48 and len({r['document_id'] for r in rows})==8
    grouped=defaultdict(list)
    for row in rows:
        assert row['split']=='diagnostic' and row['diagnostic_only']
        grouped[row['question_pair_id']].append(row)
    assert len(grouped)==24 and {r['length_variant'] for r in rows}=={256,2048,4096}
    for a,b in grouped.values():
        assert a['prefix_ids']==b['prefix_ids'] and a['context_text']==b['context_text']
        assert a['suffix_ids']!=b['suffix_ids'] and a['answer']!=b['answer']
        assert a['counterfactual_wrong_code']==b['answer'] and b['counterfactual_wrong_code']==a['answer']


def test_parent_and_manifest_pins_fail_closed_before_model_execution(tmp_path):
    main=next(node for node in tree().body if isinstance(node,ast.FunctionDef) and node.name=='main')
    start=next(i for i,node in enumerate(main.body) if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='manifest' for t in node.targets))
    checks=ast.Module(body=main.body[start+1:start+3],type_ignores=[])
    namespace=dict(ROOT=ROOT,manifest=MANIFEST,digest_file=sha,FROZEN_PARENT_SHA256=PARENT_SHA,FROZEN_MANIFEST_SHA256=MANIFEST_SHA)
    exec(compile(checks,str(NEW),'exec'),namespace)
    namespace['FROZEN_PARENT_SHA256']='changed'
    with pytest.raises(RuntimeError,match='parent'):exec(compile(checks,str(NEW),'exec'),namespace)
    namespace['FROZEN_PARENT_SHA256']=PARENT_SHA;namespace['FROZEN_MANIFEST_SHA256']='changed'
    with pytest.raises(RuntimeError,match='exact frozen 48-row'):exec(compile(checks,str(NEW),'exec'),namespace)


def test_both_question_success_is_primary_and_first_fact_shortcut_fails():
    pair=functions('pair_records')['pair_records'];rows=[json.loads(line) for line in MANIFEST.read_text().splitlines() if line]
    for shortcut in (False,True):
        records={}
        for row in rows:
            answer=row['all_project_codes'][row['document_fact_order'][0]] if shortcut else row['answer']
            correct=float(answer==row['answer']);wrong=answer==row['counterfactual_wrong_code']
            records['lazy_natural',row['example_id']]=dict(example_id=row['example_id'],prediction=answer,wrong_code=row['counterfactual_wrong_code'],
                strict_em=correct,em=correct,correct_code_present=bool(correct),wrong_code_present=wrong,terminated_with_eos=True)
        outcomes=pair(rows,['lazy_natural'],records)
        assert len(outcomes)==24
        assert all(o['both_strict_correct']==(0. if shortcut else 1.) for o in outcomes)
        assert all(o['row_strict_em']==(.5 if shortcut else 1.) for o in outcomes)
