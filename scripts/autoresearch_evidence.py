"""Conservative exact evidence spans for existing, unchanged prefix token IDs.

No language model, semantic matching, normalization or fuzzy search is used.
All exact matches are retained. Fast-tokenizer offsets are trusted only after
retokenizing the decoded prefix reproduces the actual prefix IDs exactly.
"""


def _unavailable(reason, **metadata):
    return dict(status='unavailable',strategy=None,reason=reason,spans=[],
                token_indices=[],**metadata)


def _occurrences(text,literal,ranges):
    """Exact, case-sensitive literal search; avoid substring word fragments."""
    result=[]
    def word(character):return character.isalnum() or character=='_'
    for lo,hi in ranges:
        start=lo
        while start<=hi-len(literal):
            position=text.find(literal,start,hi)
            if position<0:break
            end=position+len(literal)
            left=not (word(literal[0]) and position>lo and word(text[position-1]))
            right=not (word(literal[-1]) and end<hi and word(text[end]))
            if left and right:result.append((position,end))
            start=position+1
    return sorted(set(result))


def align_evidence(tokenizer,row):
    """Return alignment metadata; never mutates row or its token lists.

    status/strategy/reason, character spans in decoded prefix, and physical
    prefix token indices are explicit. Missing offsets, round-trip mismatch,
    absent exact context, absent support and absent answers remain unavailable.
    Fallback exact answer matches are literal locations, not semantic evidence.
    """
    prefix=list(row.get('prefix_ids',[]))
    if not prefix:return _unavailable('empty_prefix_ids')
    text=tokenizer.decode(prefix,skip_special_tokens=False)
    try:
        encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    except (ValueError,TypeError,NotImplementedError):
        return _unavailable('tokenizer_offsets_unavailable')
    if list(encoded.get('input_ids',[]))!=prefix:
        return _unavailable('decoded_prefix_does_not_round_trip',prefix_tokens=len(prefix))
    offsets=encoded.get('offset_mapping')
    if offsets is None or len(offsets)!=len(prefix):
        return _unavailable('tokenizer_offset_count_mismatch',prefix_tokens=len(prefix))
    if any(len(pair)!=2 or not 0<=pair[0]<=pair[1]<=len(text) for pair in offsets):
        return _unavailable('invalid_tokenizer_offsets',prefix_tokens=len(prefix))
    context=row.get('context_text')
    if context is not None:
        if not isinstance(context,str) or not context:
            return _unavailable('empty_or_invalid_context_text',prefix_tokens=len(prefix))
        # Locate whole exact document, not answer literals in system instructions.
        ranges=_occurrences(text,context,[(0,len(text))])
        if not ranges:
            return _unavailable('exact_context_not_present_in_decoded_prefix',prefix_tokens=len(prefix))
        scope='exact_context_text'
    else:
        ranges=[(0,len(text))]
        scope='decoded_prefix_without_context_boundary'
    raw=row.get('support_annotation')
    supports=([raw] if isinstance(raw,str) else
              [x for x in raw if isinstance(x,str)] if isinstance(raw,(list,tuple)) else [])
    placeholders={'NA','N/A','UNKNOWN'}
    supports=[s for s in supports if s and s.strip().upper() not in placeholders]
    answers=row.get('answers',[])
    if isinstance(answers,str):answers=[answers]
    answers=[a for a in answers if isinstance(a,str) and a and a.strip().upper() not in placeholders]
    for strategy,literals in [('exact_support_annotation',supports),('exact_answer_literal',answers)]:
        spans=[]
        for literal in dict.fromkeys(literals):
            for start,end in _occurrences(text,literal,ranges):
                indices=[i for i,(a,b) in enumerate(offsets) if b>a and b>start and a<end]
                if indices:
                    spans.append(dict(char_start=start,char_end=end,text=literal,token_indices=indices))
        if spans:
            positions=sorted({i for span in spans for i in span['token_indices']})
            return dict(status='available',strategy=strategy,reason=None,spans=spans,
                token_indices=positions,prefix_tokens=len(prefix),search_scope=scope,
                exact_matches=len(spans),ambiguous_multiple_matches=len(spans)>1,
                interpretation=('Exact support annotation span; descriptive evidence alignment.'
                    if strategy=='exact_support_annotation' else
                    'Exact answer-literal locations; no claim that each occurrence is the causal supporting evidence.'))
    return _unavailable('no_exact_support_or_answer_literal',prefix_tokens=len(prefix),search_scope=scope)


def main():
    """Tokenizer-only coverage report over answerable rows; no model loading."""
    import argparse
    from collections import Counter
    import hashlib
    import json
    from pathlib import Path
    from transformers import AutoTokenizer
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--tokenizer',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    manifest=Path(args.manifest)
    tokenizer_path=Path(args.tokenizer)
    output=Path(args.output)
    raw=manifest.read_bytes()
    rows=[json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    records=[]
    for row in rows:
        if not row.get('answerable',True):continue
        result=align_evidence(tokenizer,row)
        records.append(dict(example_id=row['example_id'],document_id=row['document_id'],
            split=row['split'],**result))
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    value=dict(scope='Tokenizer-only exact alignment; no semantic model, original manifest unchanged',
        manifest_sha256=hashlib.sha256(raw).hexdigest(),utility_sha256=digest(__file__),
        tokenizer_files_sha256={p.name:digest(p) for p in sorted(tokenizer_path.iterdir())
            if p.name in {'tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt'}},
        original_rows=len(rows),answerable_rows=len(records),
        excluded_unanswerable_rows=len(rows)-len(records),
        status_counts=dict(Counter(r['status'] for r in records)),
        strategy_counts=dict(Counter(r['strategy'] or 'unavailable' for r in records)),
        reason_counts=dict(Counter(r.get('reason') or 'available' for r in records)),records=records)
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() and output.read_text()!=text:
        raise FileExistsError('Refusing to overwrite changed coverage report')
    output.write_text(text)
    print(json.dumps({k:v for k,v in value.items() if k!='records'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
