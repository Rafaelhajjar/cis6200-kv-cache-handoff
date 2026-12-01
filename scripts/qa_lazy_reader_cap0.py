"""Versioned cap0 surrogate for the unchanged hard-routed lazy reader.

The hard forward, inference reader and raw map/query derivatives are unchanged.
Inactive relative scores are capped at zero only in the biased straight-through
router response. This is a conditioning candidate, not a correctness fix.
"""
import math
import torch
from no_distillation_chunked_reader import ChunkedLazyAttention


class QALazyAttention:
    def __init__(self):
        self.inference=ChunkedLazyAttention()

    def clear(self):
        self.inference.clear()

    def __call__(self,query,source_key,source_value,routes,source_heads,key_maps,key_bias,
                 value_maps,value_bias,native_key,native_value,*,query_positions,
                 prefix_positions=None,native_positions=None,scaling=None,gates=None):
        if gates is None:
            return self.inference(query,source_key,source_value,routes,source_heads,
                key_maps,key_bias,value_maps,value_bias,native_key,native_value,
                query_positions=query_positions,prefix_positions=prefix_positions,
                native_positions=native_positions,scaling=scaling)
        batch,hq,t,d=query.shape
        h,e=source_heads.shape
        g=hq//h;n=source_key.shape[-2];r=native_key.shape[-2]
        q=query.reshape(batch,h,g,t,d)*(d**-.5 if scaling is None else scaling)
        sk=source_key[:,source_heads];sv=source_value[:,source_heads]
        pulled=torch.einsum('bhgtd,hesd->bhegts',q,key_maps)
        scores=torch.einsum('bhegtd,bhend->bhegtn',pulled,sk)
        scores=scores+torch.einsum('bhgtd,hed->bhegt',q,key_bias)[...,None]
        qp=query_positions[None].expand(batch,-1) if query_positions.ndim==1 else query_positions
        pp=torch.arange(n,device=q.device) if prefix_positions is None else prefix_positions.to(q.device)
        allowed=pp[None,None,:]<=qp[:,:,None]
        scores=scores.masked_fill(~allowed[:,None,None,None],-torch.inf)
        gate=gates.permute(0,1,3,2)[:,:,:,None,None,:]
        shift=scores.masked_fill(gate==0,-torch.inf).amax(-1).amax(2)
        ns=torch.einsum('bhgtd,bhrd->bhgtr',q,native_key)
        np=torch.arange(n,n+r,device=q.device) if native_positions is None else native_positions.to(q.device)
        ns=ns.masked_fill(~(np[None,None,:]<=qp[:,:,None])[:,None,None],-torch.inf)
        if r:shift=torch.maximum(shift,ns.amax(-1))
        shift=shift.detach()
        relative=scores-shift[:,:,None,:,:,None]
        cap=0.0  # New biased router surrogate; inactive response <= selected max.
        relative=torch.where(gate!=0,relative,relative.clamp(max=cap))
        w=relative.exp()*gate
        mass=w.sum(-1)
        pooled=torch.einsum('bhegtn,bhend->bhegtd',w,sv)
        mapped=torch.einsum('bhegtd,hedf->bhegtf',pooled,value_maps)
        numerator=(mapped+mass[...,None]*value_bias[None,:,:,None,None,:]).sum(2)
        denominator=mass.sum(2)
        if r:
            nw=(ns-shift[...,None]).exp()
            numerator=numerator+torch.einsum('bhgtr,bhrd->bhgtd',nw,native_value)
            denominator=denominator+nw.sum(-1)
        return (numerator/denominator[...,None]).reshape(batch,hq,t,d)
