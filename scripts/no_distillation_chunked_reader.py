"""The same routed read, packed in short source blocks to bound padding.

Each head's selected positions are partitioned by expert and blocked into 128
positions. At most E*127 padding slots per target KV head are introduced.
Pooling is reduced across blocks before applying the value map.
"""
import torch
from no_distillation_batched_reader import BatchedLazyAttention


class ChunkedLazyAttention(BatchedLazyAttention):
    block_size=128

    def pack(self,sk,sv,routes,heads,prefix_positions):
        key=(sk.data_ptr(),sv.data_ptr(),routes.data_ptr(),heads.data_ptr())
        if key in self.cache:
            return self.cache[key][0]
        batch,hs,n,ds=sk.shape
        h,e=heads.shape
        positions=torch.arange(n,device=sk.device) if prefix_positions is None else prefix_positions.to(sk.device)
        chunks=[]
        maximum=0
        # Routing is compile-time. One CPU route copy avoids per-group GPU syncs.
        cpu_routes=routes.cpu()
        for b in range(batch):
            rows=[]
            for j in range(h):
                row=[]
                for expert in range(e):
                    ix=torch.nonzero(cpu_routes[b,j]==expert,as_tuple=False).flatten()
                    row.extend((expert,part) for part in ix.split(self.block_size) if len(part))
                rows.append(row)
                maximum=max(maximum,len(row))
            chunks.append(rows)
        indices=torch.zeros(batch,h,maximum,self.block_size,dtype=torch.long)
        valid=torch.zeros_like(indices,dtype=torch.bool)
        expert_ids=torch.zeros(batch,h,maximum,dtype=torch.long)
        for b in range(batch):
            for j in range(h):
                for c,(expert,ix) in enumerate(chunks[b][j]):
                    indices[b,j,c,:len(ix)]=ix
                    valid[b,j,c,:len(ix)]=True
                    expert_ids[b,j,c]=expert
        indices,valid,expert_ids=[x.to(sk.device) for x in (indices,valid,expert_ids)]
        bindex=torch.arange(batch,device=sk.device)[:,None,None,None]
        source_heads=torch.gather(heads[None].expand(batch,-1,-1),2,expert_ids)[...,None]
        pk,pv=sk[bindex,source_heads,indices],sv[bindex,source_heads,indices]
        assignments=torch.nn.functional.one_hot(expert_ids,e).to(sk.dtype)
        result=(pk,pv,positions[indices],valid,expert_ids,assignments)
        self.cache[key]=(result,(sk,sv,routes,heads))
        return result

    def __call__(self,query,source_key,source_value,routes,source_heads,key_maps,key_bias,
                 value_maps,value_bias,native_key,native_value,*,query_positions,
                 prefix_positions=None,native_positions=None,scaling=None,gates=None):
        if gates is not None:
            raise ValueError("Chunked reader is inference only")
        batch,hq,t,dt=query.shape
        h,e=source_heads.shape
        g=hq//h
        n=source_key.shape[-2]
        r=native_key.shape[-2]
        q=query.reshape(batch,h,g,t,dt)*(dt**-.5 if scaling is None else scaling)
        pk,pv,pp,valid,expert_ids,assignments=self.pack(source_key,source_value,routes,source_heads,prefix_positions)
        bindex=torch.arange(batch,device=q.device)[:,None,None]
        hindex=torch.arange(h,device=q.device)[None,:,None]
        all_pulled=torch.einsum('bhgtd,hesd->bhegts',q,key_maps)
        pulled=all_pulled[bindex,hindex,expert_ids]
        all_bias=torch.einsum('bhgtd,hed->bhegt',q,key_bias)
        biases=all_bias[bindex,hindex,expert_ids]
        scores=torch.einsum('bhcgtd,bhcsd->bhcgts',pulled,pk)+biases[...,None]
        qp=query_positions[None].expand(batch,-1) if query_positions.ndim==1 else query_positions
        allowed=valid[:,:,:,None,:] & (pp[:,:,:,None,:]<=qp[:,None,None,:,None])
        scores=scores.masked_fill(~allowed[:,:,:,None,:,:],-torch.inf)
        ns=torch.einsum('bhgtd,bhrd->bhgtr',q,native_key)
        np=torch.arange(n,n+r,device=q.device) if native_positions is None else native_positions.to(q.device)
        ns=ns.masked_fill(~(np[None,None,:]<=qp[:,:,None])[:,None,None,:,:],-torch.inf)
        maximum=scores.amax(-1).amax(2)
        if r:
            maximum=torch.maximum(maximum,ns.amax(-1))
        w=torch.exp(scores-maximum[:,:,None,:,:,None])
        chunk_mass=w.sum(-1)
        chunk_pool=torch.einsum('bhcgts,bhcsd->bhcgtd',w,pv)
        mass=torch.einsum('bhcgt,bhce->bhegt',chunk_mass,assignments)
        pooled=torch.einsum('bhcgtd,bhce->bhegtd',chunk_pool,assignments)
        mapped=torch.einsum('bhegtd,hedf->bhegtf',pooled,value_maps)
        numerator=(mapped+mass[...,None]*value_bias[None,:,:,None,None,:]).sum(2)
        denominator=mass.sum(2)
        if r:
            nw=torch.exp(ns-maximum[...,None])
            numerator=numerator+torch.einsum('bhgtr,bhrd->bhgtd',nw,native_value)
            denominator=denominator+nw.sum(-1)
        return (numerator/denominator[...,None]).reshape(batch,hq,t,dt)
