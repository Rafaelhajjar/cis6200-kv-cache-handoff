"""Shared teacher/source preparation and deterministic phase optimizer details."""
from collections import OrderedDict
import math,time
import torch
from baseline_quality_cost import common as c, mechanisms as m
from cis6200_llm_research.handoff import models as h

class TensorLRU:
    def __init__(self,maximum=512*1024**2):self.maximum=maximum;self.items=OrderedDict();self.bytes=0
    @staticmethod
    def size(value):
        if isinstance(value,torch.Tensor):return value.numel()*value.element_size()
        return sum(TensorLRU.size(v) for v in value)
    def get(self,key):
        value=self.items.pop(key,None)
        if value is not None:self.items[key]=value
        return value
    def put(self,key,value):
        size=self.size(value)
        if size>self.maximum:return
        if key in self.items:self.bytes-=self.size(self.items.pop(key))
        while self.items and self.bytes+size>self.maximum:
            _,old=self.items.popitem(last=False);self.bytes-=self.size(old)
        self.items[key]=value;self.bytes+=size

@torch.no_grad()
def prepare(a,b,row,raw=False,teacher=True,source_lru=None,teacher_lru=None,meter=None):
    # Teacher is released before source/student allocation, keeping 2K cases bounded.
    probabilities=None;stats={'teacher_prefill_calls':0,'teacher_continuation_calls':0,'source_prefill_calls':0,
        'teacher_cache_hit':False,'source_cache_hit':False,'teacher_wall_including_cpu_copy_seconds':0.,
        'teacher_forward_input_positions':0,'source_forward_input_positions':0}
    if teacher:
        if b.device.type=='mps':torch.mps.synchronize()
        started=time.perf_counter()
        probabilities=None if teacher_lru is None else teacher_lru.get(row['example_id'])
        stats['teacher_cache_hit']=probabilities is not None
        if probabilities is None:
            cache=h.prefill(b,row['prefix_ids'])
            out=m.continue_tokens(b,row['suffix_ids']+row['gold_ids'][:-1],cache,keep=len(row['gold_ids']))
            probabilities=out.logits.float().softmax(-1).cpu();del cache,out
            stats.update(teacher_prefill_calls=1,teacher_continuation_calls=1,
                teacher_forward_input_positions=len(row['prefix_ids'])+len(row['suffix_ids'])+len(row['gold_ids'])-1)
            if teacher_lru is not None:teacher_lru.put(row['example_id'],probabilities)
        stats['teacher_wall_including_cpu_copy_seconds']=time.perf_counter()-started
        probabilities=probabilities.to(b.device)
    key=(row['document_id'],raw)
    cache=None if source_lru is None else source_lru.get(key)
    stats['source_cache_hit']=cache is not None
    if a.device.type=='mps':torch.mps.synchronize()
    started=time.perf_counter()
    if cache is None:
        prefix,_=m.boundary(row,raw)
        stats.update(source_prefill_calls=1,source_forward_input_positions=len(prefix))
        if raw:
            captured=m.capture_prefix(a,prefix,cpu=True);cache=m.as_raw(captured);del captured
        else:cache=tuple(tuple(t.cpu() for t in pair) for pair in h.prefill(a,prefix))
        if source_lru is not None:source_lru.put(key,cache)
    stats['source_wall_including_cpu_copy_seconds']=time.perf_counter()-started
    if meter is not None:meter.update(stats)
    return tuple(tuple(t.to(a.device) for t in pair) for pair in cache),probabilities

def phase_lr(base_lr,step,total,cosine):
    c.require(1<=step<=total,'Invalid optimizer phase step')
    if not cosine:return base_lr
    warm=max(1,math.ceil(.05*total))
    if step<=warm:return base_lr*step/warm
    return base_lr*.5*(1+math.cos(math.pi*(step-warm)/(total-warm)))

def enable_mapper(module,family):
    module.eval().requires_grad_(True)
    if family=='cachelink':module.base.requires_grad_(False)
    return [p for p in module.parameters() if p.requires_grad]

def step(mapper,a,b,row,cache,probabilities,optimizer,params,kl_only,kl_weight):
    optimizer.zero_grad(set_to_none=True)
    loss,ce,kl=m.objective(mapper,a,b,row,cache,probabilities,kl_only=kl_only,kl_weight=kl_weight)
    c.require(bool(torch.isfinite(loss)),'Nonfinite training objective')
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    values={'loss':float(loss.detach().cpu()),'ce':float(ce.detach().cpu()),'kl':float(kl.detach().cpu()),
            'gradient_norm':float(norm.detach().cpu()),'scored_positions':len(row['gold_ids'])}
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    del loss,ce,kl,norm
    return values
