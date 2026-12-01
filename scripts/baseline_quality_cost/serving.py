"""Inference-only reusable compiled-prefix storage and sequential generation.

Prefix installation is charged once per document. Each question resets the
logical length; tail writes never touch prefix bytes. Attention sees a view of
only the active length, never the unfilled capacity. Ordinary DynamicCache is
kept as the quality/parity reference.
"""
import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from baseline_quality_cost import common as c, mechanisms as m

class GrowPrefixLayer(DynamicLayer):
    def __init__(self,key,value,tail_capacity):
        super().__init__()
        c.require(not torch.is_grad_enabled(),'Reusable prefix cache is inference only')
        c.require(key.shape==value.shape and key.ndim==4 and tail_capacity>0,'Invalid paired prefix/capacity')
        self.dtype,self.device=key.dtype,key.device;self.prefix_length=key.shape[-2]
        self.capacity=self.prefix_length+tail_capacity
        shape=(*key.shape[:-2],self.capacity,key.shape[-1])
        self.key_buffer=torch.empty(shape,dtype=key.dtype,device=key.device)
        self.value_buffer=torch.empty(shape,dtype=value.dtype,device=value.device)
        self.key_buffer[...,:self.prefix_length,:].copy_(key)
        self.value_buffer[...,:self.prefix_length,:].copy_(value)
        self.is_initialized=True;self.reset_prefix()
    def reset_prefix(self):
        self.keys=self.key_buffer[...,:self.prefix_length,:]
        self.values=self.value_buffer[...,:self.prefix_length,:]
    def update(self,key_states,value_states,cache_kwargs=None):
        c.require(not torch.is_grad_enabled(),'Reusable prefix cache is inference only')
        start=self.get_seq_length();end=start+key_states.shape[-2]
        c.require(end<=self.capacity and key_states.shape==value_states.shape,'Prefix tail capacity exceeded')
        if cache_kwargs is not None and cache_kwargs.get('cache_position') is not None:
            # Shape is checked here; full token-position equality is checked by
            # forward_ids construction without inserting a per-layer GPU sync.
            c.require(tuple(cache_kwargs['cache_position'].shape)==(end-start,),'Wrong cache position shape')
        self.key_buffer[...,start:end,:].copy_(key_states)
        self.value_buffer[...,start:end,:].copy_(value_states)
        self.keys=self.key_buffer[...,:end,:];self.values=self.value_buffer[...,:end,:]
        return self.keys,self.values

def reusable_prefix(prefix,tail_capacity,identity=None):
    cache=DynamicCache()
    cache._cis6200_identity=identity
    cache.layers.extend(GrowPrefixLayer(k,v,tail_capacity) for k,v in prefix)
    return cache

def reset_prefix(cache):
    for layer in cache.layers:
        c.require(isinstance(layer,GrowPrefixLayer),'Wrong reusable prefix implementation')
        layer.reset_prefix()

def forward_ids(model,ids,cache):
    c.require(ids and not torch.is_grad_enabled(),'Nonempty inference continuation required')
    n=cache.get_seq_length();positions=torch.arange(n,n+len(ids),device=model.device)
    return model(input_ids=torch.tensor([ids],device=model.device),past_key_values=cache,use_cache=True,
                 position_ids=positions[None],cache_position=positions,
                 attention_mask=torch.ones(1,n+len(ids),device=model.device,dtype=torch.long),logits_to_keep=1)

@torch.no_grad()
def generate_prefix(model,tokenizer,suffix,prefix,cap=64,optimized=True,prepared=None,expected_identity=None):
    c.require(cap>0 and suffix,'Invalid decode boundary')
    if optimized:
        if prepared is not None:
            c.require(expected_identity is not None and prepared._cis6200_identity==expected_identity,'Prepared document/checkpoint identity mismatch')
        cache=prepared if prepared is not None else reusable_prefix(prefix,len(suffix)+cap)
        reset_prefix(cache);out=forward_ids(model,suffix,cache)
    else:
        c.require(prepared is None,'Reference path cannot receive optimized cache')
        out=m.continue_tokens(model,suffix,prefix,keep=1)
    tokens=[]
    for i in range(cap):
        token=int(out.logits[0,-1].argmax());tokens.append(token)
        if token in c.EOS or i+1==cap:break
        out=forward_ids(model,[token],out.past_key_values)
    return {'answer':tokenizer.decode(tokens,skip_special_tokens=True).strip(),'token_ids':tokens}

@torch.no_grad()
def forced_replay(model,suffix,history,cache):
    """A suffix prefill then L-1 single-token steps, each retaining full vocab work."""
    c.require(history and all(type(x) is int for x in history),'Fixed nonempty token history required')
    reset_prefix(cache);out=forward_ids(model,suffix,cache)
    decisions=[out.logits[0,-1].argmax()]
    for token in history[:-1]:
        out=forward_ids(model,[token],out.past_key_values);decisions.append(out.logits[0,-1].argmax())
    # One final transfer after the whole interval; no synchronization per token.
    return torch.stack(decisions),out.past_key_values

def logical_cache_bytes(cache):
    if isinstance(cache,DynamicCache):
        return sum(t.numel()*t.element_size() for layer in cache.layers for t in
                   ((layer.key_buffer,layer.value_buffer) if isinstance(layer,GrowPrefixLayer) else (layer.keys,layer.values)))
    return sum(t.numel()*t.element_size() for pair in cache for t in pair)
