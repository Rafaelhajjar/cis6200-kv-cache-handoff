"""Training-only RepLiQA expansion from one pinned public parquet release.

Only document IDs are decoded before exclusion. Context hashes are checked on
UTF-8 bytes before string decoding; excluded QA fields are never materialized.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'src'))
from autoresearch_qa_data import TOKENIZER_REVISION,metadata,finish_row,write_json,write_manifest,digest
from cis6200_llm_research.handoff.data import answerable,audit

REVISION='bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd'
SOURCE_SHA256='bac515a40521a2f1b15bf20dc65c07920d9d3e565a315d42d840866bcd8f6f03'
URL=f'https://huggingface.co/datasets/ServiceNow/repliqa/resolve/{REVISION}/data/repliqa_0-00000-of-00001.parquet'
DEFAULT_OUTPUT='results/autoresearch/20261128-qa-interface/data-expansion-64'


def exclusions(root=ROOT):
    paths=['data/processed/handoff/repliqa.jsonl','data/processed/handoff/synthetic.jsonl',
           'data/processed/handoff-smoke/repliqa.jsonl','data/processed/handoff-smoke/synthetic.jsonl',
           'results/autoresearch/20261128-qa-interface/data/natural.jsonl',
           'results/autoresearch/20261128-qa-interface/data/synthetic.jsonl',
           'results/comparisons/20261104-initial-baselines-calibration6144/evaluation-examples.jsonl']
    docs,hashes=set(),set();sources={}
    for name in paths:
        path=Path(root)/name
        if not path.exists():raise FileNotFoundError(path)
        for line in path.open():
            row=metadata(line)
            docs.add(row['document_id']);hashes.add(row['context_sha256'])
        sources[name]=digest(path.read_bytes())
    return docs,hashes,sources


def select_families(indices,load_context,load_questions,tokenizer,excluded_docs,excluded_hashes,
                    count=64,seed=620028,max_document_tokens=1500,max_gold_tokens=64):
    if count<1 or max_document_tokens<1 or max_gold_tokens<2:
        raise ValueError('Positive family/context budget and answer+EOS budget >=2 required')
    if any(len(v)!=5 for v in indices.values()):
        raise ValueError('Pinned RepLiQA families must have exactly five source questions')
    candidates=sorted(set(indices)-set(excluded_docs))
    random.Random(seed).shuffle(candidates)
    selected=[];documents=[];seen_questions=set();counts=Counter()
    counts['source_document_families']=len(indices)
    counts['source_families_excluded_by_id']=len(set(indices)&set(excluded_docs))
    for doc in candidates:
        counts['allowed_context_buffers_read']+=1
        context_payload=load_context(doc)
        context_hash=digest(context_payload)
        if context_hash in excluded_hashes:
            counts['families_excluded_by_context_hash']+=1
            continue  # No tokenization or question/answer decode for aliases.
        context=context_payload.decode('utf-8') if isinstance(context_payload,bytes) else context_payload
        counts['allowed_context_strings_decoded']+=1
        tokens=tokenizer.encode(context,add_special_tokens=False)
        if not 0<len(tokens)<=max_document_tokens:
            counts['families_excluded_document_length']+=1
            continue
        questions=load_questions(doc)
        counts['allowed_family_QA_batches_decoded']+=1
        if len(questions)!=5 or any(q['document_id']!=doc for q in questions):
            raise ValueError('Incomplete/misassigned question family')
        if len({q['question_id'] for q in questions})!=5:
            raise ValueError('Duplicate source question IDs within family')
        eligible=[q for q in questions if answerable(q['answer'],q.get('long_answer'))]
        if not eligible:
            counts['families_excluded_no_answerable_questions']+=1
            continue
        if any(len(tokenizer.encode(q['answer'],add_special_tokens=False))+1>max_gold_tokens for q in eligible):
            counts['families_excluded_gold_length']+=1
            continue  # Reject the whole family, never silently drop long answers.
        family=[]
        for q in eligible:
            if q['question_id'] in seen_questions:
                raise ValueError('Question ID occurs in multiple selected families')
            row=finish_row(tokenizer,dict(example_id=q['question_id'],document_id=doc,
                source_name='repliqa',source_revision=REVISION,source_split='repliqa_0',split='train',
                context_text=context,question=q['question'],answers=[q['answer']],answerable=True,
                initial_qa_eligible=True,support_annotation=q.get('long_answer'),length_variant='natural',
                document_topic=q.get('document_topic'),document_path=q.get('document_path'),
                construction_seed=seed,distractor_document_ids=[]))
            family.append(row);seen_questions.add(q['question_id'])
        selected.extend(family);documents.append(doc)
        counts['selected_source_questions']+=5
        counts['selected_answerable_questions']+=len(family)
        counts['selected_unanswerable_questions_not_emitted']+=5-len(family)
        if len(documents)==count:break
    if len(documents)!=count:
        raise ValueError(f'Only {len(documents)} eligible disjoint families, need {count}')
    audit(selected)
    if {r['document_id'] for r in selected}&set(excluded_docs) or {r['context_sha256'] for r in selected}&set(excluded_hashes):
        raise RuntimeError('Expansion leaked excluded documents or contexts')
    return selected,documents,dict(counts)


def download(path):
    import requests
    path=Path(path)
    if path.exists():return
    path.parent.mkdir(parents=True,exist_ok=True)
    with requests.get(URL,stream=True,timeout=60) as response:
        response.raise_for_status()
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            for chunk in response.iter_content(1024*1024):stream.write(chunk)
        if temporary.read_bytes()[:4]!=b'PAR1':raise ValueError('Public download is not parquet')
        if digest(temporary.read_bytes())!=SOURCE_SHA256:raise ValueError('Pinned parquet SHA256 differs')
        temporary.replace(path)
        write_json(path.parent/'DOWNLOAD.json',dict(url=URL,revision=REVISION,split='repliqa_0',
            etag=response.headers.get('etag'),bytes=path.stat().st_size,sha256=digest(path.read_bytes()),
            license='CC-BY-4.0',model_or_inference_api_used=False))


def prepare(tokenizer,output,source,count=64,seed=620028):
    import pyarrow as pa
    import pyarrow.parquet as pq
    output,source=Path(output),Path(source)
    if digest(source.read_bytes())!=SOURCE_SHA256:raise ValueError('Source is not the pinned parquet content')
    excluded_docs,excluded_hashes,source_hashes=exclusions()
    write_json(output/'exclusion-registry.json',dict(document_ids=sorted(excluded_docs),
        context_hashes=sorted(excluded_hashes),source_manifest_hashes=source_hashes,
        protected_contexts_or_QA_deserialized=False))
    parquet=pq.ParquetFile(source)
    ids=parquet.read(columns=['document_id']).column('document_id').to_pylist()
    indices=defaultdict(list)
    for i,doc in enumerate(ids):indices[doc].append(i)
    contexts=parquet.read(columns=['document_extracted']).column('document_extracted')
    # Arrow buffers contain public parquet data, but as_py/to_pylist is called
    # only after ID exclusion, then context-hash exclusion before QA decode.
    qa=None
    def load_context(doc):
        if doc in excluded_docs:raise RuntimeError('Protected context access')
        return contexts[indices[doc][0]].as_buffer().to_pybytes()
    def load_questions(doc):
        nonlocal qa
        if doc in excluded_docs:raise RuntimeError('Protected QA access')
        if qa is None:
            qa=parquet.read(columns=['document_id','document_topic','document_path','question_id','question','answer','long_answer'])
        return qa.take(pa.array(indices[doc])).to_pylist()
    rows,docs,stats=select_families(indices,load_context,load_questions,tokenizer,
        excluded_docs,excluded_hashes,count,seed)
    original=[json.loads(line) for line in (ROOT/'results/autoresearch/20261128-qa-interface/data/natural.jsonl').open()]
    validation=[r for r in original if r['split']=='validation']
    nested=set(docs[:14])
    subset=[r for r in rows if r['document_id'] in nested]
    reports={
        'train':write_manifest(output/'natural-train64.jsonl',rows),
        'nested_train14':write_manifest(output/'natural-nested-train14.jsonl',subset),
        'combined':write_manifest(output/'natural64-with-original-validation.jsonl',rows+validation),
        'nested_combined':write_manifest(output/'natural-new14-with-original-validation.jsonl',subset+validation),
    }
    from autoresearch_results import validation_signature
    if validation_signature(rows+validation)!=validation_signature(original):
        raise RuntimeError('Original validation inputs changed')
    record=dict(status='prepared_not_trained',source_url=URL,source_revision=REVISION,source_split='repliqa_0',
        preparation_script_sha256=digest(Path(__file__).read_bytes()),
        source_parquet_sha256=digest(source.read_bytes()),source_parquet_bytes=source.stat().st_size,
        source_num_rows=len(ids),source_num_document_families=len(indices),license='CC-BY-4.0',
        tokenizer_revision=TOKENIZER_REVISION,tokenizer_path='original frozen target snapshot',
        tokenizer_json_sha256=digest((ROOT/'results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target/tokenizer.json').read_bytes()),
        seed=seed,max_document_tokens=1500,max_gold_tokens_including_EOS=64,
        selected_document_ids=docs,nested14_document_ids=docs[:14],selection_statistics=stats,
        excluded_document_ids=len(excluded_docs),excluded_context_hashes=len(excluded_hashes),
        source_manifest_hashes=source_hashes,manifests=reports,
        validation_preserved=True,validation_signature=validation_signature(original),
        original_validation_rows=len(validation),original_validation_answerable_questions=sum(r['answerable'] for r in validation),
        protected_contexts_or_QA_converted_to_python=False,model_forward=False,training=False,
        attribution='RepLiQA, ServiceNow, Monteiro et al., NeurIPS Datasets 2024, CC BY 4.0',
        caveat='Old14 to new64 changes both document identity and amount; nested new14 versus new64 supports a size-only contrast at fixed update budget.')
    write_json(output/'PREPARATION.json',record)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=DEFAULT_OUTPUT)
    parser.add_argument('--source')
    parser.add_argument('--documents',type=int,default=64)
    parser.add_argument('--seed',type=int,default=620028)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    output=ROOT/args.output
    source=Path(args.source) if args.source else output/'raw/repliqa_0-00000-of-00001.parquet'
    if args.download:download(source)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'results/comparisons/20261104-initial-baselines-calibration6144/input-snapshot/models/target',local_files_only=True)
    record=prepare(tokenizer,output,source,args.documents,args.seed)
    print(json.dumps(dict(status=record['status'],documents=len(record['selected_document_ids']),
        questions=record['manifests']['train']['examples'],manifests=record['manifests'],
        statistics=record['selection_statistics'],validation_preserved=True),indent=2))


if __name__=='__main__':main()
