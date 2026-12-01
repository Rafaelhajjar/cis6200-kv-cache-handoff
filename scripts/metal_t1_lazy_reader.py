"""Unvalidated three-stage MPS T=1 inference prototype; frozen packing/algebra.

Importing this module never compiles a shader. Only an eligible no-grad MPS
call can do so. CPU/unsupported calls delegate to the unchanged chunked reader.
No training or deployment-speed claim is established by the CPU tests.
"""
from collections import Counter
import math

import torch
from no_distillation_chunked_reader import ChunkedLazyAttention

SCALE=128**-.5
BLOCK=128
MAX_PARTIALS=128

METAL_SOURCE=r'''
#include <metal_stdlib>
using namespace metal;

inline float nan_max(float a, float b) {
    return isnan(a) ? a : (isnan(b) ? b : max(a,b));
}

// One128-thread group per(query head,expert). Maps are[source,target].
kernel void pull_query(
    const device float* q [[buffer(0)]],
    const device float* km [[buffer(1)]],
    const device float* kb [[buffer(2)]],
    device float* pulled [[buffer(3)]],
    device float* bias [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
    const uint he=group.x, qh=he/4, e=he%4, h=qh/2;
    threadgroup float qs[128];
    qs[lane]=q[qh*128+lane]*0.08838834764831845f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value=0.0f;
    for(uint d=0;d<128;++d) value+=qs[d]*km[((h*4+e)*128+lane)*128+d];
    pulled[(qh*4+e)*128+lane]=value;
    if(lane==0) {
        float b=0.0f;
        for(uint d=0;d<128;++d) b+=qs[d]*kb[(h*4+e)*128+d];
        bias[qh*4+e]=b;
    }
}

// params=[source_chunks,native_length,prefix_length,total_chunks,has_native_pos].
// Each partial is[max,mass,128 pooled-V coordinates]. No global atomics.
kernel void pool_chunks(
    const device float* q [[buffer(0)]],
    const device float* pulled [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    const device float* pk [[buffer(3)]],
    const device float* pv [[buffer(4)]],
    const device long* pp [[buffer(5)]],
    const device bool* valid [[buffer(6)]],
    const device long* expert_ids [[buffer(7)]],
    const device float* nk [[buffer(8)]],
    const device float* nv [[buffer(9)]],
    const device long* qp [[buffer(10)]],
    const device long* np [[buffer(11)]],
    const device long* params [[buffer(12)]],
    device float* partial [[buffer(13)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
    const uint qh=group.x, c=group.y, h=qh/2;
    const uint C=uint(params[0]), R=uint(params[1]), N=uint(params[2]), total=uint(params[3]);
    const bool source=c<C;
    const uint ix=source ? c*128+lane : (c-C)*128+lane;
    const uint packed=(h*C+c)*128+lane;
    bool allowed;
    float score=-INFINITY;
    if(source) {
        allowed=valid[packed] && pp[packed]<=qp[0];
        if(allowed) {
            const uint e=uint(expert_ids[h*C+c]);
            score=bias[qh*4+e];
            float dot=0.0f;
            for(uint d=0;d<128;++d) dot+=pulled[(qh*4+e)*128+d]*pk[packed*128+d];
            score+=dot;
        }
    } else {
        allowed=ix<R && ((params[4]!=0 ? np[ix] : long(N)+long(ix))<=qp[0]);
        if(allowed) {
            score=0.0f;
            for(uint d=0;d<128;++d) score+=(q[qh*128+d]*0.08838834764831845f)*nk[(h*R+ix)*128+d];
        }
    }
    threadgroup float reduction[128];
    threadgroup float weights[128];
    reduction[lane]=score;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint stride=64;stride>0;stride/=2) {
        if(lane<stride) reduction[lane]=nan_max(reduction[lane],reduction[lane+stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float maximum=reduction[0];
    weights[lane]=maximum==-INFINITY ? 0.0f : metal::precise::exp(score-maximum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float pooled=0.0f;
    if(source) {
        for(uint j=0;j<128;++j) pooled+=weights[j]*pv[((h*C+c)*128+j)*128+lane];
    } else {
        const uint start=(c-C)*128;
        for(uint j=0;j<128 && start+j<R;++j) pooled+=weights[j]*nv[(h*R+start+j)*128+lane];
    }
    const uint out=(qh*total+c)*130;
    partial[out+2+lane]=pooled;
    if(lane==0) {
        float mass=0.0f;
        for(uint j=0;j<128;++j) mass+=weights[j];
        partial[out]=maximum;
        partial[out+1]=mass;
    }
}

kernel void merge_push(
    const device float* partial [[buffer(0)]],
    const device long* expert_ids [[buffer(1)]],
    const device float* vm [[buffer(2)]],
    const device float* vb [[buffer(3)]],
    const device long* params [[buffer(4)]],
    device float* out [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 group [[threadgroup_position_in_grid]]) {
    const uint qh=group.x, h=qh/2, C=uint(params[0]), total=uint(params[3]);
    threadgroup float maximum;
    threadgroup float scales[128];
    threadgroup float pools[4*128];
    threadgroup float masses[5];
    threadgroup float denominator;
    if(lane==0) {
        float m=-INFINITY;
        for(uint c=0;c<total;++c) m=nan_max(m,partial[(qh*total+c)*130]);
        maximum=m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane<total) {
        const float m=partial[(qh*total+lane)*130];
        scales[lane]=(maximum==-INFINITY || m==-INFINITY) ? 0.0f : metal::precise::exp(m-maximum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p0=0.0f,p1=0.0f,p2=0.0f,p3=0.0f,native_pool=0.0f;
    // Each source expert/dimension is merged ONCE, then shared by output coordinates.
    for(uint c=0;c<total;++c) {
        const float p=partial[(qh*total+c)*130+2+lane]*scales[c];
        if(c>=C) native_pool+=p;
        else {
            const uint e=uint(expert_ids[h*C+c]);
            if(e==0) p0+=p; else if(e==1) p1+=p; else if(e==2) p2+=p; else p3+=p;
        }
    }
    pools[lane]=p0;pools[128+lane]=p1;pools[256+lane]=p2;pools[384+lane]=p3;
    if(lane<5) {
        float mass=0.0f;
        for(uint c=0;c<total;++c) {
            const uint e=c>=C ? 4 : uint(expert_ids[h*C+c]);
            if(e==lane) mass+=partial[(qh*total+c)*130+1]*scales[c];
        }
        masses[lane]=mass;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane==0) denominator=masses[0]+masses[1]+masses[2]+masses[3]+masses[4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value=native_pool;
    for(uint e=0;e<4;++e) {
        float mapped=0.0f;
        for(uint s=0;s<128;++s) mapped+=pools[e*128+s]*vm[((h*4+e)*128+s)*128+lane];
        value+=mapped+masses[e]*vb[(h*4+e)*128+lane];
    }
    out[qh*128+lane]=value/denominator;
}
'''


def layout_rejection(query,source_key,source_value,routes,source_heads,key_maps,key_bias,
                     value_maps,value_bias,native_key,native_value,query_positions,
                     prefix_positions=None,native_positions=None,scaling=None):
    """Portable metadata-only eligibility checks; does not inspect tensor values."""
    if tuple(query.shape)!=(1,16,1,128):return 'query_shape'
    if source_key.ndim!=4 or source_key.shape[:2]!=(1,8) or source_key.shape[-1]!=128 or source_key.shape[-2]<1:return 'source_shape'
    n=source_key.shape[-2]
    if source_value.shape!=source_key.shape:return 'source_value_shape'
    if tuple(routes.shape)!=(1,8,n) or tuple(source_heads.shape)!=(8,4):return 'route_head_shape'
    if tuple(key_maps.shape)!=(8,4,128,128) or value_maps.shape!=key_maps.shape:return 'map_shape'
    if tuple(key_bias.shape)!=(8,4,128) or value_bias.shape!=key_bias.shape:return 'bias_shape'
    if native_key.ndim!=4 or native_key.shape[:2]!=(1,8) or native_key.shape[-1]!=128 or native_value.shape!=native_key.shape:return 'native_shape'
    floats=[query,source_key,source_value,key_maps,key_bias,value_maps,value_bias,native_key,native_value]
    if any(x.dtype!=torch.float32 for x in floats):return 'dtype'
    if any(not x.is_contiguous() for x in [query,key_maps,key_bias,value_maps,value_bias,native_key,native_value]):return 'layout'
    if source_heads.dtype!=torch.int64:return 'head_dtype'
    if query_positions.dtype!=torch.int64 or query_positions.numel()!=1 or not query_positions.is_contiguous():return 'query_positions'
    if prefix_positions is not None and (prefix_positions.dtype!=torch.int64 or tuple(prefix_positions.shape)!=(n,)):return 'prefix_positions'
    r=native_key.shape[-2]
    if native_positions is not None and (native_positions.dtype!=torch.int64 or tuple(native_positions.shape)!=(r,) or not native_positions.is_contiguous()):return 'native_positions'
    if scaling is not None and (not isinstance(scaling,(int,float)) or float(scaling)!=SCALE):return 'scaling'
    return None


class MetalT1LazyAttention:
    """Same callable interface; shader compiled lazily only for eligible MPS calls."""
    def __init__(self):
        self.reference=ChunkedLazyAttention()
        self.library=None
        self.workspaces={}
        self.stats=Counter()

    def clear(self):
        self.reference.clear();self.workspaces.clear()

    def reset_stats(self):self.stats.clear()

    def memory_accounting(self):
        """Logical tensor bytes, not allocator/driver peak-memory measurement.

        The extra retained state is the workspace; frozen packed K/V remain
        unchanged. The typed metadata and output are allocated on every call.
        The shader library and Metal threadgroup memory are not Tensor storage.
        """
        workspace=sum(t.numel()*t.element_size() for values in self.workspaces.values() for t in values)
        packed=sum(t.numel()*t.element_size() for values,_ in self.reference.cache.values() for t in values)
        return dict(additional_persistent_workspace_bytes=workspace,
                    peak_additional_workspace_bytes=self.stats['peak_workspace_bytes'],
                    workspace_entries=len(self.workspaces),
                    unchanged_reference_packed_cache_logical_bytes=packed,
                    per_eligible_call_metadata_bytes=5*8,
                    per_eligible_call_output_bytes=16*128*4,
                    excludes='allocator reservation, shader library, threadgroup scratch and original source/model tensors')

    def __call__(self,query,source_key,source_value,routes,source_heads,key_maps,key_bias,
                 value_maps,value_bias,native_key,native_value,*,query_positions,
                 prefix_positions=None,native_positions=None,scaling=None,gates=None):
        args=(query,source_key,source_value,routes,source_heads,key_maps,key_bias,value_maps,value_bias,native_key,native_value)
        kwargs=dict(query_positions=query_positions,prefix_positions=prefix_positions,native_positions=native_positions,scaling=scaling,gates=gates)
        self.stats['calls']+=1
        tensors=list(args)+[query_positions]+([prefix_positions] if prefix_positions is not None else [])+([native_positions] if native_positions is not None else [])
        reason='gates' if gates is not None else ('grad_enabled' if torch.is_grad_enabled() else None)
        if reason is None and any(t.device.type!='mps' or t.device!=query.device for t in tensors):reason='device'
        if reason is None:reason=layout_rejection(*args,query_positions,prefix_positions,native_positions,scaling)
        if reason is not None:
            self.stats['fallback_'+reason]+=1
            return self.reference(*args,**kwargs)
        pk,pv,pp,valid,eids,_=self.reference.pack(source_key,source_value,routes,source_heads,prefix_positions)
        c=pk.shape[2];r=native_key.shape[-2];total=c+math.ceil(r/BLOCK)
        if total>MAX_PARTIALS or any(not x.is_contiguous() for x in [pk,pv,pp,valid,eids]):
            self.stats['fallback_packed_layout_or_capacity']+=1
            return self.reference(*args,**kwargs)
        if self.library is None:
            # Compile failure is explicit, never a silent "fast" reference fallback.
            self.library=torch.mps.compile_shader(METAL_SOURCE)
            self.stats['shader_compiles']+=1
        key=(pk.data_ptr(),pv.data_ptr(),total)
        if key not in self.workspaces:
            self.workspaces[key]=(torch.empty((16,4,128),device=query.device,dtype=query.dtype),
                                  torch.empty((16,4),device=query.device,dtype=query.dtype),
                                  torch.empty((16,total,130),device=query.device,dtype=query.dtype))
            self.stats['workspace_allocations']+=1
            self.stats['peak_workspace_bytes']=max(self.stats['peak_workspace_bytes'],
                sum(t.numel()*t.element_size() for values in self.workspaces.values() for t in values))
        pulled,bias,partial=self.workspaces[key]
        # Typed GPU metadata avoids guessing the Python scalar→MSL integer ABI.
        # This small creation/copy is INSIDE each timed call, not hidden in prep.
        params=torch.tensor([c,r,source_key.shape[-2],total,int(native_positions is not None)],device=query.device,dtype=torch.int64)
        out=torch.empty((1,16,1,128),device=query.device,dtype=query.dtype)
        np=query_positions if native_positions is None else native_positions
        self.library.pull_query(query,key_maps,key_bias,pulled,bias,threads=[64*128,1,1],group_size=[128,1,1])
        self.library.pool_chunks(query,pulled,bias,pk,pv,pp,valid,eids,native_key,native_value,query_positions,np,params,partial,
                                 threads=[16*128,total,1],group_size=[128,1,1])
        self.library.merge_push(partial,eids,value_maps,value_bias,params,out,threads=[16*128,1,1],group_size=[128,1,1])
        self.stats['metal_calls']+=1;self.stats['shader_dispatches']+=3;self.stats['metadata_tensors']+=1
        return out


def staged_t1_cpu_reference(query,source_key,source_value,routes,source_heads,key_maps,key_bias,
                            value_maps,value_bias,native_key,native_value,*,query_positions,
                            prefix_positions=None,native_positions=None,scaling=None,block_size=128):
    """Independent CPU staged-merge algebra, general small shapes for CPU tests.

    This is not execution or validation of the Metal source. It gathers directly
    by route, independent of the frozen packing implementation.
    """
    if query.device.type!='cpu' or query.shape[0]!=1 or query.shape[-2]!=1:
        raise ValueError('CPU reference requires batch1/T1 CPU inputs')
    _,hq,_,dt=query.shape;h,e=source_heads.shape;g=hq//h;n=source_key.shape[-2];r=native_key.shape[-2]
    if block_size<1:raise ValueError('Positive block size required')
    pp=torch.arange(n) if prefix_positions is None else prefix_positions
    np=torch.arange(n,n+r) if native_positions is None else native_positions
    qp=query_positions.reshape(-1)[0]
    q=query[0,:,0]*(dt**-.5 if scaling is None else scaling)
    outputs=[]
    for qh in range(hq):
        head=qh//g;parts=[]
        for expert in range(e):
            index=torch.nonzero(routes[0,head]==expert,as_tuple=False).flatten()
            sh=int(source_heads[head,expert])
            pulled=key_maps[head,expert]@q[qh]
            bias=(key_bias[head,expert]*q[qh]).sum()
            for ix in index.split(block_size):
                if not len(ix):continue
                scores=source_key[0,sh,ix]@pulled+bias
                allowed=pp[ix]<=qp
                if not bool(allowed.any()):continue
                scores=scores.masked_fill(~allowed,-torch.inf)
                maximum=scores.max();weights=(scores-maximum).exp()
                parts.append((expert,maximum,weights.sum(),weights@source_value[0,sh,ix]))
        for start in range(0,r,block_size):
            end=min(r,start+block_size);allowed=np[start:end]<=qp
            if not bool(allowed.any()):continue
            scores=(native_key[0,head,start:end]@q[qh]).masked_fill(~allowed,-torch.inf)
            maximum=scores.max();weights=(scores-maximum).exp()
            parts.append((None,maximum,weights.sum(),weights@native_value[0,head,start:end]))
        if not parts:
            outputs.append(torch.full((dt,),float('nan'),dtype=query.dtype));continue
        maximum=torch.stack([p[1] for p in parts]).max()
        masses=[query.new_zeros(()) for _ in range(e)]
        pools=[source_value.new_zeros(source_value.shape[-1]) for _ in range(e)]
        native_pool=query.new_zeros(dt);native_mass=query.new_zeros(())
        for expert,m,z,p in parts:
            scale=(m-maximum).exp()
            if expert is None:native_mass=native_mass+scale*z;native_pool=native_pool+scale*p
            else:masses[expert]=masses[expert]+scale*z;pools[expert]=pools[expert]+scale*p
        numerator=native_pool
        for expert in range(e):numerator=numerator+pools[expert]@value_maps[head,expert]+masses[expert]*value_bias[head,expert]
        outputs.append(numerator/(sum(masses)+native_mass))
    return torch.stack(outputs)[None,:,None]
