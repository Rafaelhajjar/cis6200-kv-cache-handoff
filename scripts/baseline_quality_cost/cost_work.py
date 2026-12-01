"""Consistent sequential timed workloads for native, translated and lazy readers."""
from dataclasses import dataclass
import time,json,hashlib
import torch
from baseline_quality_cost import common as c,mechanisms as m,serving as s
from baseline_quality_cost.artifacts import load_mapper
from baseline_quality_cost.provenance import accepted_mapper
from cis6200_llm_research.handoff import models as h

def synchronize(device):
    if device.type=='mps':torch.mps.synchronize()

def unique_bytes(tensors):
    storages={}
    for t in tensors:
        if t is not None and t.numel():
            storage=t.untyped_storage();storages[(str(t.device),storage.data_ptr(),storage.nbytes())]=storage.nbytes()
    return sum(storages.values())

def flatten(cache):return [t for pair in cache for t in pair]

@dataclass
class Session:
    work:object
    base:object
    prefix:object=None
    current:object=None
    identity:object=None
    preparation_profile:object=None
    def first(self,suffix):
        if self.work.mode=='lazy':
            logits,self.current=self.work.module.continue_logits(self.work.target,suffix,self.base,last_only=True)
            return logits
        if self.work.optimized:s.reset_prefix(self.base);self.current=self.base
        else:self.current=m.readonly_mount(self.prefix)
        out=s.forward_ids(self.work.target,suffix,self.current);self.current=out.past_key_values;return out.logits
    def next(self,token):
        if self.work.mode=='lazy':
            logits,self.current=self.work.module.continue_logits(self.work.target,[token],self.current,last_only=True)
            return logits
        out=s.forward_ids(self.work.target,[token],self.current);self.current=out.past_key_values;return out.logits
    def retained_tensors(self):
        if self.work.mode=='lazy':
            state=self.base if self.current is None else self.current
            return flatten(state.source_cache)+list(state.routes)+flatten(state.native_tail)
        if self.work.optimized:return [t for l in self.base.layers for t in (l.key_buffer,l.value_buffer)]
        return flatten(self.prefix)+([] if self.current is None else [t for l in self.current.layers for t in (l.keys,l.values)])

class Work:
    def __init__(self,job,spec,a,b,tokenizer,direct):
        self.job,self.spec,self.a,self.b,self.tokenizer,self.direct=job,spec,a,b,tokenizer,direct
        self.mode=spec['mode'];self.id=spec['id'];self.module=None;self.optimized=True
        self.target=a if self.mode=='native_A' else b
        if self.mode=='mapper':
            # accepted_mapper reads these only; do not mutate the actual job config.
            from types import SimpleNamespace
            accepted_mapper(SimpleNamespace(cfg=spec),spec['checkpoint'])
            self.module=load_mapper(job,spec['checkpoint'],torch)
            generation=c.load(spec['generation']['path'])
            proof=c.load(generation['frozen_verification']['path'])
            c.require(proof['status']=='complete' and proof['checkpoint']==spec['checkpoint'],'Quality proof/checkpoint mismatch')
            self.optimized=proof['optimized_prefix_storage']
        elif self.mode=='lazy':
            import run_no_distillation_comparison as helpers
            self.module=helpers.make_module('routed_lazy_mse',a.config,b.config).to(b.device)
            payload=torch.load(c.path(spec['checkpoint']['path']),map_location='cpu',weights_only=True,mmap=True)
            c.require(payload['step']==720,'Fixed lazy checkpoint changed');self.module.load_state_dict(payload['state'],strict=True)
            self.module.eval().requires_grad_(False);del payload
        else:c.require(self.mode in ('native_A','native_B'),'Unknown serving method')
        self.raw=isinstance(self.module,m.HeadwiseKV)
        self.before=None if self.module is None else c.original.state_hash(self.module,torch)
    def source(self,row):
        if self.mode=='native_B':return None
        prefix,_=m.boundary(row,self.raw)
        if self.raw:
            captured=m.capture_prefix(self.a,prefix,cpu=False);return m.as_raw(captured)
        return h.prefill(self.a,prefix)
    def identity(self,row):
        return (row['document_id'],self.spec['checkpoint']['sha256'],self.raw,
                hashlib.sha256(json.dumps(row['prefix_ids']).encode()).hexdigest())
    def prepare(self,row,source,capacity,profile=False):
        identity=self.identity(row)
        if self.mode=='lazy':
            state=self.module.compile(source,self.a,self.b,row['prefix_ids'])
            session=Session(self,state,identity=identity)
            if profile:session.preparation_profile={'known_live_unique_tensor_bytes_at_install':unique_bytes(session.retained_tensors()),
                'materialized_target_prefix_bytes':0,'scope':'Logical stage-point coexistence; not transient peak'}
            return session
        prefix=h.prefill(self.b,row['prefix_ids']) if self.mode=='native_B' else (source if self.mode=='native_A' else self.module(source,self.a,self.b))
        session=Session(self,s.reusable_prefix(prefix,capacity,identity),identity=identity) if self.optimized else Session(self,None,prefix=prefix,identity=identity)
        if profile:
            session.preparation_profile={'known_live_unique_tensor_bytes_at_install':unique_bytes(
                ([] if source is None else flatten(source))+flatten(prefix)+session.retained_tensors()),
                'materialized_target_prefix_bytes':unique_bytes(flatten(prefix)),
                'scope':'Actual source/mapped/installed storage coexistence at one stage point; excludes temporary activations and is not a peak'}
        return session
    def suffix(self,row):return m.boundary(row,self.raw)[1]
    def weights_bytes(self):
        return 0 if self.module is None else unique_bytes(list(self.module.parameters())+list(self.module.buffers()))
    def verify(self):
        c.require(self.module is None or c.original.state_hash(self.module,torch)==self.before,'Cost work mutated mapper')

@torch.no_grad()
def timed_question(work,session,row,history=None,cap=64,clock_origin=None):
    """One TTFT boundary, then one synchronized sequential decode interval.

    Both forced and natural paths execute full-vocabulary argmax. Forced paths
    retain decisions on device through the decode interval for EVERY method;
    natural paths convert each selected ID to host for normal autoregression.
    """
    # Caller synchronizes the outer interval. Do not flush unpaid preparation
    # between it and suffix processing: the first-token clock includes both.
    c.require(session.identity==work.identity(row),'Prepared cost document/checkpoint/representation mismatch')
    device=work.target.device;begin=time.perf_counter()
    origin=begin if clock_origin is None else clock_origin
    before_calls=work.direct.stats['metal_calls'] if work.mode=='lazy' else 0
    logits=session.first(work.suffix(row));first=int(logits[0,-1].argmax());synchronize(device)
    first_end=time.perf_counter();tokens=[first];decisions=[];transitions=0
    decode_begin=time.perf_counter()
    if history is not None:
        c.require(history,'Empty controlled history')
        for previous in history[:-1]:
            logits=session.next(previous);decisions.append(logits[0,-1].argmax());transitions+=1
    else:
        while tokens[-1] not in c.EOS and len(tokens)<cap:
            logits=session.next(tokens[-1]);tokens.append(int(logits[0,-1].argmax()));transitions+=1
    synchronize(device);end=time.perf_counter()
    if work.mode=='lazy':
        c.require(work.direct.stats['pack_fallback_calls']==0 and
                  work.direct.stats['metal_calls']-before_calls==28*(transitions+1),'Direct reader fallback or missing calls')
    # Keep small GPU decisions until the entire question group is timed.
    # No diagnostics, memory scans or text decoding occur between questions.
    return {'first':first,'tokens':tokens,'decisions':decisions,'transitions':transitions,'begin':begin,
            'origin':origin,'first_end':first_end,'decode_begin':decode_begin,'end':end}

def describe_question(work,row,history,raw,cap=64):
    first,tokens,decisions,transitions=(raw[k] for k in ('first','tokens','decisions','transitions'))
    begin,origin,first_end,decode_begin,end=(raw[k] for k in ('begin','origin','first_end','decode_begin','end'))
    greedy_decisions=[first]+([] if not decisions else torch.stack(decisions).cpu().tolist())
    fields={'case_id':row['example_id'],'document_id':row['document_id'],'prefix_tokens':len(row['prefix_ids']),
        'question_tokens':len(work.suffix(row)),'output_tokens':len(history) if history is not None else len(tokens),
        'subsequent_token_transitions':transitions,'switch_to_first_token_seconds':first_end-origin,
        'question_first_token_seconds':first_end-begin,'decode_seconds':end-decode_begin,
        'answer_token_complete_seconds':end-origin,'question_token_complete_seconds':end-begin,
        'decode_seconds_per_transition':None if transitions==0 else (end-decode_begin)/transitions,
        'forced_history':history is not None,'greedy_decision_ids':greedy_decisions if history is not None else tokens}
    if history is None:
        fields.update(token_ids=tokens,answer=work.tokenizer.decode(tokens,skip_special_tokens=True).strip(),
                      eos=tokens[-1] in c.EOS,hit_cap=len(tokens)==cap and tokens[-1] not in c.EOS)
    return fields

@torch.no_grad()
def workload(work,rows,boundary,forced):
    c.require(boundary in ('required-source','full-pipeline','prepared-state'),'Unknown timing boundary')
    if not forced:c.require(all(set(row)=={'example_id','document_id','prefix_ids','suffix_ids'} for row in rows),
                            'Natural generation accepts tokenized source/question fields only')
    capacity=max(len(work.suffix(r))+(len(r['gold_ids']) if forced else 64) for r in rows)
    source=None;session=None;source_seconds=None;preparation_seconds=None
    if boundary!='full-pipeline':
        synchronize(work.target.device);start=time.perf_counter();source=work.source(rows[0]);synchronize(work.target.device)
        source_seconds=time.perf_counter()-start
        if boundary=='prepared-state':
            start=time.perf_counter();session=work.prepare(rows[0],source,capacity,profile=True);del source;synchronize(work.target.device)
            preparation_seconds=time.perf_counter()-start
    synchronize(work.target.device);start=time.perf_counter()
    if boundary=='full-pipeline':source=work.source(rows[0])
    if session is None:session=work.prepare(rows[0],source,capacity);del source
    raw_records=[]
    for i,row in enumerate(rows):
        # First question's TTFT includes unpaid prep; later ones start from the
        # same independent prepared prefix. No prefix is rebuilt between Qs.
        raw_records.append(timed_question(work,session,row,row['gold_ids'] if forced else None,
                                      clock_origin=start if i==0 else None))
    synchronize(work.target.device);end=time.perf_counter()
    device=work.target.device
    memory={'state_unique_storage_bytes':unique_bytes(session.retained_tensors()),
        'adapter_unique_storage_bytes':work.weights_bytes(),
        'active_receiver_weight_unique_storage_bytes':unique_bytes(list(work.target.parameters())+list(work.target.buffers())),
        'mps_current_allocated_bytes':torch.mps.current_allocated_memory() if device.type=='mps' else None,
        'mps_driver_allocated_bytes':torch.mps.driver_allocated_memory() if device.type=='mps' else None,
        'scope':'Snapshot after last question; allocated capacity counted; not exact peak',
        'idle_shared_lazy_workspace_present_in_process':bool(work.direct.scratch)}
    records=[describe_question(work,row,row['gold_ids'] if forced else None,raw) for row,raw in zip(rows,raw_records)]
    records[0]['question_first_token_includes_queued_preparation']=boundary!='prepared-state'
    return {'boundary':boundary,'method_id':work.id,'questions':len(rows),'records':records,
        'document_workload_seconds':end-start,'isolated_source_preparation_seconds':source_seconds,
        'isolated_handoff_preparation_seconds':preparation_seconds,
        'ordinary_A_cache_applicable':not work.raw,'native_A_cache_retained_after_translation':work.mode in ('lazy','native_A'),
        'resident_model_roles':['A','B'],'observed_memory_scope':'Whole warm process includes both resident models and shared idle lazy workspace; logical method state separate',
        'logical_required_source_bytes':0 if work.mode=='native_B' else 28*2*8*(len(rows[0]['prefix_ids'])-(1 if work.raw else 0))*128*4,
        'logical_retained_state_after_last_question_bytes':unique_bytes(session.retained_tensors()),
        'memory_snapshot_after_last_question':memory,'preparation_stage_profile':session.preparation_profile,
        'preparation_profile_scope':'Direct isolated setup measurement on same input in prepared-state scenario; not isolated in primary required/full intervals',
        'reader_workspace':work.direct.memory_accounting() if work.mode=='lazy' else None,
        'first_token_boundary_sync':True,'per_operation_sync_inside_decode':False}
