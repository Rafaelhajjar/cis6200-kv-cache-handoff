"""Inference-only batched evaluation of the existing routed lazy algebra.

Packs selected SOURCE K/V into padded expert groups once per source state.
No translated target-prefix K/V is constructed. Padding adds work and storage;
this is an implementation change, not a memory-compression claim.
"""
import torch


class BatchedLazyAttention:
    def __init__(self):
        self.cache = {}

    def clear(self):
        self.cache.clear()

    def pack(self, sk, sv, routes, heads, prefix_positions):
        key=(sk.data_ptr(),sv.data_ptr(),routes.data_ptr(),heads.data_ptr())
        if key in self.cache:
            return self.cache[key][0]
        batch,hs,n,ds=sk.shape
        h,e=heads.shape
        positions=torch.arange(n,device=sk.device) if prefix_positions is None else prefix_positions.to(sk.device)
        counts=torch.nn.functional.one_hot(routes.long(),e).sum(-2)
        size=int(counts.max())
        indices=torch.zeros(batch,h,e,size,dtype=torch.long,device=sk.device)
        valid=torch.zeros_like(indices,dtype=torch.bool)
        for b in range(batch):
            for j in range(h):
                for expert in range(e):
                    ix=torch.nonzero(routes[b,j]==expert,as_tuple=False).flatten()
                    indices[b,j,expert,:len(ix)]=ix
                    valid[b,j,expert,:len(ix)]=True
        bindex=torch.arange(batch,device=sk.device)[:,None,None,None]
        source_heads=heads[None,:,:,None].expand(batch,h,e,size)
        pk=sk[bindex,source_heads,indices]
        pv=sv[bindex,source_heads,indices]
        pp=positions[indices]
        result=(pk,pv,pp,valid)
        # Retain the tensors establishing pointer identity until clear().
        self.cache[key]=(result,(sk,sv,routes,heads))
        return result

    def __call__(self,query,source_key,source_value,routes,source_heads,key_maps,key_bias,
                 value_maps,value_bias,native_key,native_value,*,query_positions,
                 prefix_positions=None,native_positions=None,scaling=None,gates=None):
        if gates is not None:
            raise ValueError("Batched reader is inference only")
        batch,hq,t,dt=query.shape
        h,e=source_heads.shape
        g=hq//h
        n=source_key.shape[-2]
        r=native_key.shape[-2]
        scaling=dt**-.5 if scaling is None else scaling
        q=query.reshape(batch,h,g,t,dt)*scaling
        pk,pv,pp,valid=self.pack(source_key,source_value,routes,source_heads,prefix_positions)
        pulled=torch.einsum('bhgtd,hesd->bhegts',q,key_maps)
        scores=torch.einsum('bhegtd,bhesd->bhegts',pulled,pk)
        scores=scores+torch.einsum('bhgtd,hed->bhegt',q,key_bias)[...,None]
        qp=query_positions[None].expand(batch,-1) if query_positions.ndim==1 else query_positions
        allowed=valid[:,:,:,None,:] & (pp[:,:,:,None,:]<=qp[:,None,None,:,None])
        scores=scores.masked_fill(~allowed[:,:,:,None,:,:],-torch.inf)
        ns=torch.einsum('bhgtd,bhrd->bhgtr',q,native_key)
        np=torch.arange(n,n+r,device=q.device) if native_positions is None else native_positions.to(q.device)
        na=np[None,None,:]<=qp[:,:,None]
        ns=ns.masked_fill(~na[:,None,None,:,:],-torch.inf)
        maximum=scores.amax(-1).amax(2)
        if r:
            maximum=torch.maximum(maximum,ns.amax(-1))
        w=torch.exp(scores-maximum[:,:,None,:,:,None])
        mass=w.sum(-1)
        pooled=torch.einsum('bhegts,bhesd->bhegtd',w,pv)
        mapped=torch.einsum('bhegtd,hedf->bhegtf',pooled,value_maps)
        numerator=(mapped+mass[...,None]*value_bias[None,:,:,None,None,:]).sum(2)
        denominator=mass.sum(2)
        if r:
            nw=torch.exp(ns-maximum[...,None])
            numerator=numerator+torch.einsum('bhgtr,bhrd->bhgtd',nw,native_value)
            denominator=denominator+nw.sum(-1)
        return (numerator/denominator[...,None]).reshape(batch,hq,t,dt)
