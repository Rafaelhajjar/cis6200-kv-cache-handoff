"""Bounded natural-failure capture helpers. No model allocation or training."""
from pathlib import Path
import hashlib
import json
import shutil
import torch
from torch.nn import functional as F
from autoresearch_evidence import align_evidence
from run_autoresearch_qa import cpu_tree
from run_no_distillation_comparison import save_pt,atomic_json,sha
from capture_reader_failures import capture,materialize

CAPTURE_IDS=('zxguquid-q4','oeytdtwu-q4')
DOCUMENT_IDS=('zxguquid','oeytdtwu')
VERSION='natural-rich-v1'
MAX_PREFIX=1536
MAX_QUOTA=3*1024**3


def validate_request(args,rows):
    if args.mode!='swaps' or args.arm not in ('lazy_natural','dense_natural') or args.split!='validation':
        raise ValueError('Rich capture supports natural validation swaps only')
    if args.checkpoint not in ('final','best') or args.max_new_tokens!=64 or args.capture_cases!=0:
        raise ValueError('Require final/best, fixed64 generation and capture-cases0')
    if set(args.capture_example_ids.split(','))!=set(CAPTURE_IDS) or len(args.capture_example_ids.split(','))!=2:
        raise ValueError('Require exactly the two explicit natural failure capture IDs')
    if set(args.document_ids.split(','))!=set(DOCUMENT_IDS) or len(args.document_ids.split(','))!=2:
        raise ValueError('Require exactly the two explicit natural failure document IDs')
    if not 0<args.quota_gib<=3:
        raise ValueError('Quota must be positive and at most3GiB')
    selected={r['example_id']:r for r in rows if r['example_id'] in CAPTURE_IDS}
    if set(selected)!=set(CAPTURE_IDS):raise ValueError('Required rich capture rows absent')
    if any(r['document_id'] not in DOCUMENT_IDS or r['length_variant']!='natural' for r in rows):
        raise ValueError('Rich selection contains another document or length')
    for r in selected.values():
        if not 1<=len(r['prefix_ids'])<=MAX_PREFIX or not 1<=len(r['gold_ids'])<=24:
            raise ValueError('Rich prefix/gold bound exceeded')
    return selected


def validate_annotations(tokenizer,rows,path,manifest_sha):
    raw=Path(path).read_bytes();data=json.loads(raw)
    if data.get('manifest_sha256')!=manifest_sha:raise ValueError('Named-span manifest identity differs')
    source={r['example_id']:r for r in rows}
    entries={r['example_id']:r for r in data.get('records',[])}
    if set(entries)!=set(CAPTURE_IDS):raise ValueError('Named-span capture coverage differs')
    result={}
    for eid,entry in entries.items():
        row=source[eid]
        if entry['document_id']!=row['document_id'] or entry['prefix_tokens']!=len(row['prefix_ids']):
            raise ValueError('Named-span row/prefix identity differs')
        named=entry.get('exact_descriptive_span_alignments')
        if not isinstance(named,dict) or not named:raise ValueError('Named span annotations missing')
        for label,expected in named.items():
            literals=list(dict.fromkeys(s['text'] for s in expected['spans']))
            actual=align_evidence(tokenizer,{**row,'support_annotation':literals,'answers':[]})
            if actual!=expected or actual['status']!='available':
                raise ValueError('Named-span exact tokenizer validation differs: '+label)
        result[eid]=dict(example_id=eid,document_id=row['document_id'],prefix_tokens=len(row['prefix_ids']),
            annotation_file_sha256=hashlib.sha256(raw).hexdigest(),named_spans=named,
            interpretation='Exact analyst-specified correct/distractor literal positions; descriptive, not causal attribution')
    return result


def disk_bytes(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob('*') if p.is_file())


def tensor_storage_bytes(value):
    seen=set()
    def visit(x):
        if torch.is_tensor(x):
            storage=x.untyped_storage();key=(str(x.device),storage.data_ptr(),storage.nbytes())
            if key in seen:return 0
            seen.add(key);return storage.nbytes()
        if isinstance(x,dict):return sum(visit(v) for v in x.values())
        if isinstance(x,(tuple,list)):return sum(visit(v) for v in x)
        return 0
    return visit(value)


class Quota:
    def __init__(self,folder,limit):
        self.folder=Path(folder);self.limit=int(limit)
        if not 0<self.limit<=MAX_QUOTA:raise ValueError('Retained quota outside allowed bounds')
    def check(self,reserve=0):
        used=disk_bytes(self.folder)
        if used+reserve>self.limit:raise RuntimeError('Rich retained-output quota exceeded')
        return used
    def save(self,path,value):
        # Conservative serialization margin, before an atomic file write.
        self.check(tensor_storage_bytes(value)+16*1024**2)
        save_pt(Path(path),value)
        return self.check()


def estimate_bytes(rows,config):
    layers=config['num_hidden_layers'];qh=config['num_attention_heads'];kv=config['num_key_value_heads']
    dim=config['head_dim'];hidden=config['hidden_size'];vocab=config['vocab_size']
    total=0;cases=[]
    for row in rows:
        if row['example_id'] not in CAPTURE_IDS:continue
        n=len(row['prefix_ids']);g=len(row['gold_ids']);s=len(row['suffix_ids']);tail=s+g-1
        # Six gold views (4 oracle + native/mapped) plus maximum64 generated decisions.
        attention=layers*qh*(6*g*(n+tail)+64*(n+s+63))*4
        logits=(6*tail+(s+63))*vocab*4
        prefix=2*2*layers*kv*n*dim*4 # one A and one native-B prefix; same pair shapes here
        states=layers*(6*g+64)*(qh*dim+4*hidden)*4
        tails=2*layers*kv*(6*tail+s+63)*dim*4
        value=attention+logits+prefix+states+tails+32*1024**2
        total+=value;cases.append(dict(example_id=row['example_id'],maximum_estimated_bytes=value,
            attention_bytes=attention,logit_bytes=logits,prefix_cache_bytes=prefix,state_bytes=states,tail_bytes=tails))
    return dict(estimated_maximum_bytes=total,cases=cases,
        caveat='Analytic float32 payload estimate with64 generated decisions, metadata margin; retained actual bytes separately enforced. Not runtime or peak RAM.')


def save_prefix_caches(path,source,native,row,identity_hash,quota):
    path=Path(path);sidecar=path.with_suffix('.json')
    metadata=dict(rich_capture_version=VERSION,identity_sha256=identity_hash,example_id=row['example_id'],
        prefix_ids_sha256=hashlib.sha256(json.dumps(row['prefix_ids']).encode()).hexdigest(),
        prefix_tokens=len(row['prefix_ids']),contents=['source_A_prefix_KV','native_B_prefix_KV'])
    if path.exists() or sidecar.exists():
        if not path.exists() or not sidecar.exists():raise ValueError('Incomplete retained prefix cache; choose new tag')
        saved=json.loads(sidecar.read_text())
        if saved.get('metadata')!=metadata or saved.get('sha256')!=sha(path):raise ValueError('Retained prefix cache identity changed')
        return saved
    payload=dict(metadata=metadata,source_A_prefix_KV=cpu_tree(source),native_B_prefix_KV=cpu_tree(native))
    quota.save(path,payload)
    record=dict(path=str(path.resolve()),sha256=sha(path),actual_bytes=path.stat().st_size,
        unique_tensor_storage_bytes=tensor_storage_bytes(payload),metadata=metadata)
    atomic_json(sidecar,record);quota.check()
    return record


def span_metrics(layers,annotation):
    output=[]
    for index,layer in enumerate(layers):
        w=layer.get('attention_weights')
        if w is None:raise ValueError('Rich capture requires full attention weights')
        spans={}
        for label,item in annotation['named_spans'].items():
            ix=item['token_indices']
            if not ix or min(ix)<0 or max(ix)>=annotation['prefix_tokens']:raise ValueError('Named-span indices outside prefix')
            mass=w[...,ix].sum(-1)
            spans[label]=dict(per_query_mean_heads=mass.mean((0,1)).tolist(),
                first_query_per_head=mass[0,:,0].tolist(),mean_all_queries_heads=float(mass.mean()))
        output.append(dict(layer=index,named_span_attention_mass=spans))
    return output


def assert_reference_generation(actual,reference):
    if actual.get('token_ids')!=reference.get('token_ids') or actual.get('prediction')!=reference.get('prediction'):
        raise RuntimeError('Materialized learned/learned generation differs from pinned primary factorized reference; original failure path not reproduced')


@torch.no_grad()
def capture_states_rich(folder,bridge,a,b,tok,row,record,source,native,prefix_reference,annotation,quota):
    """Versioned parent capture_states: full weights, supplied native prefix, no duplicate prefixes."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    bridge.eval()
    state=bridge.compile(source,a,b,row['prefix_ids'])
    mapped=materialize(bridge,state) if hasattr(state,'routes') else bridge.materialize(state)
    gold=row['gold_ids'];gold=gold[:24] if len(gold)>24 else gold
    probe=row['suffix_ids']+gold[:-1]
    selected=list(range(len(row['suffix_ids'])-1,len(probe)))
    evidence=row.get('evidence_positions',[])
    teacher,reference=capture(b,probe,native,selected,evidence,True)
    logits,layers=capture(b,probe,mapped,selected,evidence,True)
    deployed,_=bridge.continue_logits(b,probe,state)
    p=logits.double().log_softmax(-1);q=deployed.detach().cpu().double().log_softmax(-1)
    parity=dict(mean_kl=float((p.exp()*(p-q)).sum(-1).mean()),
        max_abs=float((logits-deployed.cpu()).abs().max()),
        argmax_agreement=float((logits.argmax(-1)==deployed.cpu().argmax(-1)).float().mean()))
    if parity['mean_kl']>1e-5 or parity['max_abs']>.03:
        raise RuntimeError('Materialization parity failed: '+str(parity))
    tokens=record['token_ids']
    if not tokens or len(tokens)>64:raise ValueError('Generated replay exceeds fixed64 bound')
    # Full actual generated path, excluding its last token from model inputs.
    generated_probe=row['suffix_ids']+tokens[:-1]
    generated_selected=list(range(len(row['suffix_ids'])-1,len(generated_probe)))
    generated_logits,generated_layers=capture(b,generated_probe,mapped,generated_selected,evidence,True)
    quota.save(folder/'states.pt',dict(rich_capture_version=VERSION,row=row,record=record,gold_ids=gold,
        selected_query_indices=selected,evidence_positions=evidence,native_logits=teacher,native_layers=reference,
        mapped_logits=logits,mapped_layers=layers,generated_probe_ids=generated_probe,
        generated_selected_query_indices=generated_selected,generated_token_ids=tokens,
        generated_logits=generated_logits,generated_layers=generated_layers,
        routes=cpu_tree(state.routes) if hasattr(state,'routes') else None,
        source_cache=None,native_prefix_cache=None,prefix_cache_reference=prefix_reference,parity=parity,
        generated_probe_note='Forced replay of complete pinned actual free-generation path; suffix plus actual tokens[:-1], no artificial EOS input'))
    atomic_json(folder/'metrics.json',dict(parity=parity,layers=[dict(layer=i,
        native_evidence_mass=float(t['evidence_mass'][0,:,0].mean()),
        mapped_evidence_mass=float(s['evidence_mass'][0,:,0].mean()),
        residual_cosine=float(F.cosine_similarity(t['residual_output'].flatten().double(),s['residual_output'].flatten().double(),dim=0)))
        for i,(t,s) in enumerate(zip(reference,layers))]))
    atomic_json(folder/'named-span-metrics.json',dict(annotation=annotation,
        gold_native=span_metrics(reference,annotation),gold_mapped=span_metrics(layers,annotation),
        generated_mapped=span_metrics(generated_layers,annotation),
        interpretation='Full-attention exact literal span masses, descriptive not causal; gold/generated conditioning differs'))
    quota.check()
