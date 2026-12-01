"""Tokenizer-only, outcome-selected fact-position diagnostic; never training data."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

from autoresearch_qa_data import FILLER,TOKENIZER_REVISION,digest,finish_row,write_json,write_manifest

ROOT=Path(__file__).resolve().parents[1]
SOURCE='results/autoresearch/20261128-qa-interface/data/synthetic.jsonl'
OUTPUT='results/autoresearch/20261128-qa-interface/fact-position-data'
FRACTIONS=(.1,.25,.5,.75,.9)
SOURCE_IDS=tuple(f'autoresearch-620028-validation-{i:03d}-4096' for i in (3,4,6))
SELECTION=dict(zip(SOURCE_IDS,('mixed_recovered_overgeneration','persistent_capped_repetition','persistent_early_EOS')))
PANEL_KIND='outcome_selected_descriptive_position_diagnostic'


def build_rows(tokenizer,sources):
    if {r['example_id'] for r in sources}!=set(SOURCE_IDS) or len(sources)!=3:
        raise ValueError('Exactly original 4K validation families003/004/006 are required')
    output=[]
    for original in sorted(sources,key=lambda r:r['example_id']):
        if original['split']!='validation' or original['length_variant']!=4096:
            raise ValueError('Source must be the declared original4K validation row')
        fact=original['support_annotation']+'\n'
        count=4096-len(tokenizer.encode(fact,add_special_tokens=False))-8
        filler=tokenizer.encode(FILLER*(4096//10+1),add_special_tokens=False)[:count]
        cut=int(len(filler)*original['evidence_position'])
        reconstructed=tokenizer.decode(filler[:cut])+'\n'+fact+tokenizer.decode(filler[cut:])
        if reconstructed!=original['context_text']:
            raise ValueError('Original context does not match its frozen filler construction')
        padding_text=original['context_text'].replace('\n'+fact,'',1)
        for fraction in FRACTIONS:
            cut=int(len(filler)*fraction)
            context=tokenizer.decode(filler[:cut])+'\n'+fact+tokenizer.decode(filler[cut:])
            if context.replace('\n'+fact,'',1)!=padding_text:
                raise ValueError('Moving the fact changed filler bytes')
            row=finish_row(tokenizer,dict(example_id=original['example_id']+f'-position-{round(fraction*1000):03d}',
                document_id=original['document_id'],source_name='synthetic_debug',source_revision='fact_position_diagnostic_v1',
                split='diagnostic',context_text=context,question=original['question'],answers=original['answers'],
                answerable=True,support_annotation=original['support_annotation'],length_variant=4096,
                evidence_position=fraction,project=original['project'],construction_seed=original['construction_seed'],
                distractor_document_ids=[],diagnostic_only=True,outcome_selected=True,panel_kind=PANEL_KIND,
                source_example_id=original['example_id'],source_context_sha256=original['context_sha256'],
                source_context_token_count=original['context_token_count'],source_prefix_token_count=len(original['prefix_ids']),
                source_project=original['project'],source_question=original['question'],source_answer=original['answer'],
                source_fact_fraction=original['evidence_position'],source_gold_ids=original['gold_ids'],
                source_suffix_ids=original['suffix_ids'],selection_reason=SELECTION[original['example_id']],
                filler_text_sha256=digest(padding_text),filler_token_sha256=digest(json.dumps(filler)),
                filler_token_count=len(filler),fact_insertion_token=cut,actual_filler_fraction=cut/len(filler),
                context_equals_source=context==original['context_text']))
            if row['context_token_count']!=original['context_token_count'] or len(row['prefix_ids'])!=len(original['prefix_ids']):
                raise ValueError('Position intervention changed exact document/prefix token counts')
            if row['suffix_ids']!=original['suffix_ids'] or row['gold_ids']!=original['gold_ids']:
                raise ValueError('Position intervention changed question/gold token IDs')
            row['aligned_evidence_start_prefix_token']=min(row['evidence_positions'])
            row['aligned_evidence_end_prefix_token']=max(row['evidence_positions'])
            row['prefix_token_sha256']=digest(json.dumps(row['prefix_ids']))
            output.append(row)
    validate_rows(output)
    return output


def validate_rows(rows):
    if len(rows)!=15 or len({r['example_id'] for r in rows})!=15:
        raise ValueError('Exactly15 unique position rows required')
    groups=defaultdict(list)
    for row in rows:
        groups[row['source_example_id']].append(row)
        if row['split']!='diagnostic' or not row['diagnostic_only'] or not row['outcome_selected'] or row['panel_kind']!=PANEL_KIND:
            raise ValueError('Position panel must remain an outcome-selected diagnostic')
        if row['context_token_count']!=row['source_context_token_count'] or len(row['prefix_ids'])!=row['source_prefix_token_count'] or row['context_token_count']>4096:
            raise ValueError('Exact source document/prefix token count changed')
        if row['suffix_ids']!=row['source_suffix_ids'] or row['gold_ids']!=row['source_gold_ids']:
            raise ValueError('Source question/gold tokens changed')
        if row['question']!=row['source_question'] or row['project']!=row['source_project'] or row['answer']!=row['source_answer']:
            raise ValueError('Source project/question/answer changed')
        if row['prefix_token_sha256']!=digest(json.dumps(row['prefix_ids'])):
            raise ValueError('Prefix token hash changed')
        if row['context_sha256']!=digest(row['context_text']) or row['context_text'].count(row['answer'])!=1 or not row['evidence_positions']:
            raise ValueError('Missing/ambiguous evidence or context hash mismatch')
        fact='\n'+row['support_annotation']+'\n'
        if row['context_text'].count(fact)!=1 or digest(row['context_text'].replace(fact,'',1))!=row['filler_text_sha256']:
            raise ValueError('Filler bytes/fact changed')
    if set(groups)!=set(SOURCE_IDS):raise ValueError('Changed outcome-selected source families')
    for source,group in groups.items():
        if Counter(r['evidence_position'] for r in group)!=Counter(FRACTIONS):raise ValueError('Missing/duplicate positions')
        for field in ('document_id','project','question','answer','context_token_count','source_context_sha256','filler_text_sha256','filler_token_sha256'):
            if len({r[field] for r in group})!=1:raise ValueError('Unpaired field: '+field)
    return dict(rows=15,independent_families=3,fractions=list(FRACTIONS),actual_context_token_counts=sorted({r['context_token_count'] for r in rows}),
                actual_prefix_token_counts=sorted({len(r['prefix_ids']) for r in rows}),unchanged_source_anchors=sum(r['context_equals_source'] for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default=OUTPUT);args=parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer_path=ROOT/'results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target'
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    source=ROOT/SOURCE
    rows=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    selected=[r for r in rows if r['example_id'] in SOURCE_IDS]
    generated=build_rows(tokenizer,selected);output=ROOT/args.output
    manifest=write_manifest(output/'examples.jsonl',generated)
    selection_sources={}
    for row in selected:
        for arm in ('lazy_short','lazy_mixed','dense_mixed'):
            folder=ROOT/'results/autoresearch/20261128-qa-interface/campaigns'/f'{arm}-v1'/'evaluate-validation-final'
            matches=[]
            for path in folder.glob('*.json'):
                if path.name!='summary.json' and json.loads(path.read_text()).get('example_id')==row['example_id']:matches.append(path)
            if len(matches)!=1:raise ValueError('Selection provenance lacks exactly one original prediction')
            selection_sources[str(matches[0].relative_to(ROOT))]=digest(matches[0].read_bytes())
    preparation=dict(status='prepared_not_evaluated',panel_kind=PANEL_KIND,training_examples=0,model_forward=False,final_holdout_used=False,
        source_manifest=SOURCE,source_manifest_sha256=digest(source.read_bytes()),source_examples=list(SOURCE_IDS),
        selection='Post hoc selected original mixed-lazy failures004/006 and recovered003; not a random sample or held-out confirmatory panel',
        selection_prediction_sha256=selection_sources,tokenizer_revision=TOKENIZER_REVISION,
        tokenizer_json_sha256=digest((tokenizer_path/'tokenizer.json').read_bytes()),preparation_script_sha256=digest(Path(__file__).read_bytes()),
        invariants='Exact project, code, question, gold/suffix tokens, filler bytes, original4089 context tokens and4128 prefix tokens preserved; only fact insertion changes',
        interpretation='General position sensitivity; cannot isolate RoPE from other position/context effects',manifest=manifest,**validate_rows(generated))
    write_json(output/'preparation.json',preparation);print(json.dumps(dict(status='prepared_not_evaluated',**validate_rows(generated))))


if __name__=='__main__':main()
