"""Uncompiled direct-source Metal prototype, batch1/T1..128 inference only.

Eligible calls never pack or clone A's prefix. Explicit strides address original
K/V, queries, routes and native tails. One reader-wide grow-only scratch set is
reused across sequential layer calls on the ordered MPS stream. Not reentrant.
Importing this file never compiles or executes a shader.
"""
from collections import Counter
import math
import threading
import torch
from no_distillation_chunked_reader import ChunkedLazyAttention

BLOCK=128
MAX_CHUNKS=128
MAX_T=128
SCALE=128**-.5
PARAMS_COUNT=27
PARTIAL_WIDTH=517

METAL_SOURCE=r'''
#include <metal_stdlib>
using namespace metal;
inline float nan_max(float a,float b) {return isnan(a)?a:(isnan(b)?b:max(a,b));}

// p: T,N,R,C,total,hasPP,hasNP,qH,qT,qD,kH,kN,kD,vH,vN,vD,
//    nkH,nkR,nkD,nvH,nvR,nvD,routeH,routeN,qpS,ppS,npS.
kernel void direct_pull(
 const device float* q [[buffer(0)]],const device float* km [[buffer(1)]],
 const device float* kb [[buffer(2)]],const device long* p [[buffer(3)]],
 device float* pulled [[buffer(4)]],device float* bias [[buffer(5)]],
 uint lane [[thread_index_in_threadgroup]],uint3 group [[threadgroup_position_in_grid]]) {
 const uint qi=group.x/4,e=group.x%4,T=uint(p[0]),qh=qi/T,t=qi%T,h=qh/2;
 threadgroup float qs[128];
 qs[lane]=q[long(qh)*p[7]+long(t)*p[8]+long(lane)*p[9]]*0.08838834764831845f;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float v=0.0f;
 for(uint d=0;d<128;++d)v+=qs[d]*km[((h*4+e)*128+lane)*128+d];
 pulled[(qi*4+e)*128+lane]=v;
 if(lane==0){float b=0.0f;for(uint d=0;d<128;++d)b+=qs[d]*kb[(h*4+e)*128+d];bias[qi*4+e]=b;}
}

// A source-position chunk may mix all experts. Partial=[max,mass4,pool4x128].
// Native chunks use expert slot0; the merge identifies them by c>=C.
kernel void direct_pool(
 const device float* q [[buffer(0)]],const device float* pulled [[buffer(1)]],
 const device float* bias [[buffer(2)]],const device float* sk [[buffer(3)]],
 const device float* sv [[buffer(4)]],const device short* routes [[buffer(5)]],
 const device long* heads [[buffer(6)]],const device float* nk [[buffer(7)]],
 const device float* nv [[buffer(8)]],const device long* qp [[buffer(9)]],
 const device long* pp [[buffer(10)]],const device long* np [[buffer(11)]],
 const device long* p [[buffer(12)]],device float* partial [[buffer(13)]],
 uint lane [[thread_index_in_threadgroup]],uint3 group [[threadgroup_position_in_grid]]) {
 const uint qi=group.x,c=group.y,T=uint(p[0]),N=uint(p[1]),R=uint(p[2]),C=uint(p[3]),total=uint(p[4]);
 const uint qh=qi/T,t=qi%T,h=qh/2;
 const bool source=c<C;const uint ix=(source?c:c-C)*128+lane;
 threadgroup float reduction[128],weights[128];threadgroup int experts[128];
 float score=-INFINITY;int e=-1;
 if(source){
   if(ix<N){
     e=int(routes[long(h)*p[22]+long(ix)*p[23]]);
     const long sh=(e>=0 && e<4)?heads[h*4+e]:-1;
     const long position=p[5]!=0?pp[long(ix)*p[25]]:long(ix);
     if(e>=0 && e<4 && sh>=0 && sh<8 && position<=qp[long(t)*p[24]]){
       score=bias[qi*4+uint(e)];float dot=0.0f;
       for(uint d=0;d<128;++d)dot+=pulled[(qi*4+uint(e))*128+d]*sk[sh*p[10]+long(ix)*p[11]+long(d)*p[12]];
       score+=dot;
     }
   }
 }else{
   if(ix<R){
     const long position=p[6]!=0?np[long(ix)*p[26]]:long(N)+long(ix);
     if(position<=qp[long(t)*p[24]]){
       score=0.0f;
       for(uint d=0;d<128;++d)score+=(q[long(qh)*p[7]+long(t)*p[8]+long(d)*p[9]]*0.08838834764831845f)*nk[long(h)*p[16]+long(ix)*p[17]+long(d)*p[18]];
     }
   }
 }
 experts[lane]=e;reduction[lane]=score;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint stride=64;stride>0;stride/=2){if(lane<stride)reduction[lane]=nan_max(reduction[lane],reduction[lane+stride]);threadgroup_barrier(mem_flags::mem_threadgroup);}
 const float maximum=reduction[0];weights[lane]=maximum==-INFINITY?0.0f:metal::precise::exp(score-maximum);
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float v0=0.0f,v1=0.0f,v2=0.0f,v3=0.0f;
 const uint start=(source?c:c-C)*128;
 if(source){
   for(uint j=0;j<128 && start+j<N;++j){
     const int ej=experts[j];const long sh=(ej>=0 && ej<4)?heads[h*4+ej]:-1;
     if(sh>=0 && sh<8){const float v=weights[j]*sv[sh*p[13]+long(start+j)*p[14]+long(lane)*p[15]];
       if(ej==0)v0+=v;else if(ej==1)v1+=v;else if(ej==2)v2+=v;else v3+=v;}
   }
 }else{for(uint j=0;j<128 && start+j<R;++j)v0+=weights[j]*nv[long(h)*p[19]+long(start+j)*p[20]+long(lane)*p[21]];}
 const uint out=(qi*total+c)*517;
 partial[out+5+lane]=v0;partial[out+133+lane]=v1;partial[out+261+lane]=v2;partial[out+389+lane]=v3;
 if(lane<4){float mass=0.0f;for(uint j=0;j<128;++j)if(source?experts[j]==int(lane):lane==0)mass+=weights[j];partial[out+1+lane]=mass;}
 if(lane==0)partial[out]=maximum;
}

kernel void direct_merge(
 const device float* partial [[buffer(0)]],const device float* vm [[buffer(1)]],
 const device float* vb [[buffer(2)]],const device long* p [[buffer(3)]],
 device float* out [[buffer(4)]],uint lane [[thread_index_in_threadgroup]],
 uint3 group [[threadgroup_position_in_grid]]) {
 const uint qi=group.x,T=uint(p[0]),h=(qi/T)/2,C=uint(p[3]),total=uint(p[4]);
 threadgroup float maximum,scales[128],pools[512],masses[5],denominator;
 if(lane==0){float m=-INFINITY;for(uint c=0;c<total;++c)m=nan_max(m,partial[(qi*total+c)*517]);maximum=m;}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(lane<total){const float m=partial[(qi*total+lane)*517];scales[lane]=(maximum==-INFINITY || m==-INFINITY)?0.0f:metal::precise::exp(m-maximum);}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float p0=0.0f,p1=0.0f,p2=0.0f,p3=0.0f,native=0.0f;
 for(uint c=0;c<total;++c){const uint ix=(qi*total+c)*517;const float s=scales[c];
   if(c>=C)native+=partial[ix+5+lane]*s;
   else{p0+=partial[ix+5+lane]*s;p1+=partial[ix+133+lane]*s;p2+=partial[ix+261+lane]*s;p3+=partial[ix+389+lane]*s;}}
 pools[lane]=p0;pools[128+lane]=p1;pools[256+lane]=p2;pools[384+lane]=p3;
 if(lane<5){float mass=0.0f;for(uint c=0;c<total;++c)if(c<C?lane<4:lane==4)mass+=partial[(qi*total+c)*517+1+(c<C?lane:0)]*scales[c];masses[lane]=mass;}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(lane==0)denominator=masses[0]+masses[1]+masses[2]+masses[3]+masses[4];
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float value=native;
 for(uint e=0;e<4;++e){float mapped=0.0f;for(uint s=0;s<128;++s)mapped+=pools[e*128+s]*vm[((h*4+e)*128+s)*128+lane];value+=mapped+masses[e]*vb[(h*4+e)*128+lane];}
 out[qi*128+lane]=value/denominator;
}
'''


def layout_rejection(query,source_key,source_value,routes,source_heads,key_maps,key_bias,
                     value_maps,value_bias,native_key,native_value,query_positions,
                     prefix_positions=None,native_positions=None,scaling=None):
    if query.ndim!=4 or query.shape[:2]!=(1,16) or query.shape[-1]!=128 or not 1<=query.shape[-2]<=MAX_T:return 'query_shape'
    n=source_key.shape[-2] if source_key.ndim==4 else 0;t=query.shape[-2]
    if source_key.ndim!=4 or source_key.shape[:2]!=(1,8) or source_key.shape[-1]!=128 or n<1 or source_value.shape!=source_key.shape:return 'source_shape'
    if routes.shape!=(1,8,n) or source_heads.shape!=(8,4):return 'route_head_shape'
    if routes.dtype!=torch.int16 or source_heads.dtype!=torch.int64:return 'route_head_dtype'
    if key_maps.shape!=(8,4,128,128) or value_maps.shape!=key_maps.shape:return 'map_shape'
    if key_bias.shape!=(8,4,128) or value_bias.shape!=key_bias.shape:return 'bias_shape'
    if native_key.ndim!=4 or native_key.shape[:2]!=(1,8) or native_key.shape[-1]!=128 or native_value.shape!=native_key.shape:return 'native_shape'
    floats=[query,source_key,source_value,key_maps,key_bias,value_maps,value_bias,native_key,native_value]
    if any(x.dtype!=torch.float32 for x in floats):return 'dtype'
    if any(not x.is_contiguous() for x in [source_heads,key_maps,key_bias,value_maps,value_bias]):return 'map_head_layout'
    if query_positions.dtype!=torch.int64 or tuple(query_positions.shape) not in [(t,),(1,t)]:return 'query_positions'
    if prefix_positions is not None and (prefix_positions.dtype!=torch.int64 or prefix_positions.shape!=(n,)):return 'prefix_positions'
    r=native_key.shape[-2]
    if native_positions is not None and (native_positions.dtype!=torch.int64 or native_positions.shape!=(r,)):return 'native_positions'
    if scaling is not None and (not isinstance(scaling,(int,float)) or float(scaling)!=SCALE):return 'scaling'
    if math.ceil(n/BLOCK)+math.ceil(r/BLOCK)>MAX_CHUNKS:return 'capacity'
    return None


def stride_metadata(query,source_key,source_value,routes,native_key,native_value,
                    query_positions,prefix_positions=None,native_positions=None):
    """Pure shape/stride payload shared by CPU tests and actual dispatch."""
    t=query.shape[-2];n=source_key.shape[-2];r=native_key.shape[-2];c=math.ceil(n/BLOCK)
    values=[t,n,r,c,c+math.ceil(r/BLOCK),int(prefix_positions is not None),int(native_positions is not None),
        *query.stride()[1:],*source_key.stride()[1:],*source_value.stride()[1:],
        *native_key.stride()[1:],*native_value.stride()[1:],*routes.stride()[1:],
        query_positions.stride()[-1],prefix_positions.stride()[0] if prefix_positions is not None else 0,
        native_positions.stride()[0] if native_positions is not None else 0]
    assert len(values)==PARAMS_COUNT
    return values


class MetalDirectLazyAttention:
    def __init__(self):
        self.reference=ChunkedLazyAttention();self.library=None;self.scratch={};self.stats=Counter();self.owner_thread=None

    def clear(self):
        self.reference.clear();self.scratch.clear()

    def reset_stats(self):self.stats.clear()

    def memory_accounting(self):
        return dict(additional_persistent_workspace_bytes=sum(x.numel()*x.element_size() for x in self.scratch.values()),
            peak_additional_workspace_bytes=self.stats['peak_workspace_bytes'],
            peak_workspace_growth_live_logical_bytes=self.stats['peak_workspace_growth_live_logical_bytes'],
            fallback_packed_cache_logical_bytes=sum(x.numel()*x.element_size() for values,_ in self.reference.cache.values() for x in values),
            per_call_metadata_bytes=PARAMS_COUNT*8,source_or_query_contiguous_copy_bytes=0,
            latest_output_bytes=self.stats['latest_output_bytes'],eligible_retained_prefix_copies=0,
            excludes='allocator reservation, shader library, threadgroup scratch and existing model/source/state tensors')

    def _workspace(self,name,size,device):
        if name not in self.scratch or self.scratch[name].numel()<size:
            # Old and newly allocated buffers briefly coexist during growth.
            self.stats['peak_workspace_growth_live_logical_bytes']=max(self.stats['peak_workspace_growth_live_logical_bytes'],
                sum(x.numel()*x.element_size() for x in self.scratch.values())+size*4)
            self.scratch[name]=torch.empty(size,device=device,dtype=torch.float32);self.stats['workspace_allocations']+=1
            self.stats['peak_workspace_bytes']=max(self.stats['peak_workspace_bytes'],sum(x.numel()*x.element_size() for x in self.scratch.values()))
        return self.scratch[name]

    def __call__(self,query,source_key,source_value,routes,source_heads,key_maps,key_bias,
                 value_maps,value_bias,native_key,native_value,*,query_positions,
                 prefix_positions=None,native_positions=None,scaling=None,gates=None):
        args=(query,source_key,source_value,routes,source_heads,key_maps,key_bias,value_maps,value_bias,native_key,native_value)
        kwargs=dict(query_positions=query_positions,prefix_positions=prefix_positions,native_positions=native_positions,scaling=scaling,gates=gates)
        self.stats['calls']+=1
        reason='gates' if gates is not None else ('grad_enabled' if torch.is_grad_enabled() else None)
        tensors=list(args)+[query_positions]+([prefix_positions] if prefix_positions is not None else [])+([native_positions] if native_positions is not None else [])
        if reason is None and any(x.device.type!='mps' or x.device!=query.device for x in tensors):reason='device'
        if reason is None:reason=layout_rejection(*args,query_positions,prefix_positions,native_positions,scaling)
        if reason is not None:
            self.stats['fallback_'+reason]+=1;self.stats['pack_fallback_calls']+=1
            return self.reference(*args,**kwargs)
        thread=threading.get_ident()
        if self.owner_thread is not None and self.owner_thread!=thread:raise RuntimeError('Direct reader is single-thread, sequential-stream inference only')
        self.owner_thread=thread
        if self.library is None:self.library=torch.mps.compile_shader(METAL_SOURCE);self.stats['shader_compiles']+=1
        t=query.shape[-2];n=source_key.shape[-2];r=native_key.shape[-2];c=math.ceil(n/BLOCK);total=c+math.ceil(r/BLOCK);qcount=16*t
        pulled=self._workspace('pulled',qcount*4*128,query.device)
        bias=self._workspace('bias',qcount*4,query.device)
        partial=self._workspace('partial',qcount*total*PARTIAL_WIDTH,query.device)
        metadata=stride_metadata(query,source_key,source_value,routes,native_key,native_value,
                                 query_positions,prefix_positions,native_positions)
        params=torch.tensor(metadata,device=query.device,dtype=torch.int64)
        pp=query_positions if prefix_positions is None else prefix_positions
        np=query_positions if native_positions is None else native_positions
        out=torch.empty((1,16,t,128),device=query.device,dtype=torch.float32)
        self.library.direct_pull(query,key_maps,key_bias,params,pulled,bias,threads=[qcount*4*128,1,1],group_size=[128,1,1])
        self.library.direct_pool(query,pulled,bias,source_key,source_value,routes,source_heads,native_key,native_value,
            query_positions,pp,np,params,partial,threads=[qcount*128,total,1],group_size=[128,1,1])
        self.library.direct_merge(partial,value_maps,value_bias,params,out,threads=[qcount*128,1,1],group_size=[128,1,1])
        self.stats['metal_calls']+=1;self.stats['shader_dispatches']+=3;self.stats['metadata_tensors']+=1
        self.stats['latest_output_bytes']=out.numel()*out.element_size()
        self.stats['multi_token_metal_calls']+=int(t>1)
        return out


def staged_direct_cpu_reference(query,source_key,source_value,routes,source_heads,key_maps,key_bias,
        value_maps,value_bias,native_key,native_value,*,query_positions,prefix_positions=None,
        native_positions=None,scaling=None,block_size=128):
    """CPU reference partitioned by original positions, not packed expert groups.

    General small head/dimension sizes are accepted for independent tests.
    This Python implementation does not execute the MSL source.
    """
    if query.device.type!='cpu' or query.shape[0]!=1:raise ValueError('Batch1 CPU reference only')
    _,hq,t,dt=query.shape;h,e=source_heads.shape;n=source_key.shape[-2];r=native_key.shape[-2]
    if block_size<1:raise ValueError('Positive block size required')
    pp=torch.arange(n) if prefix_positions is None else prefix_positions
    np=torch.arange(n,n+r) if native_positions is None else native_positions
    qp=query_positions.reshape(-1);q=query[0]*(dt**-.5 if scaling is None else scaling)
    result=[]
    for qh in range(hq):
        head=qh//(hq//h);route=routes[0,head].long();sh=source_heads[head,route]
        ix=torch.arange(n);sk=source_key[0,sh,ix];sv=source_value[0,sh,ix];outputs=[]
        for token in range(t):
            pulled=torch.einsum('esd,d->es',key_maps[head],q[qh,token]);bias=key_bias[head]@q[qh,token]
            scores=(sk*pulled[route]).sum(-1)+bias[route];parts=[]
            for start in range(0,n,block_size):
                end=min(n,start+block_size);allowed=pp[start:end]<=qp[token]
                if not bool(allowed.any()):continue
                s=scores[start:end].masked_fill(~allowed,-torch.inf);maximum=s.max();w=(s-maximum).exp()
                masses=[];pools=[]
                for expert in range(e):
                    chosen=route[start:end]==expert;we=w*chosen
                    masses.append(we.sum());pools.append(we@sv[start:end])
                parts.append((maximum,torch.stack(masses),torch.stack(pools),None,None))
            for start in range(0,r,block_size):
                end=min(r,start+block_size);allowed=np[start:end]<=qp[token]
                if not bool(allowed.any()):continue
                s=(native_key[0,head,start:end]@q[qh,token]).masked_fill(~allowed,-torch.inf)
                maximum=s.max();w=(s-maximum).exp()
                parts.append((maximum,None,None,w.sum(),w@native_value[0,head,start:end]))
            if not parts:outputs.append(query.new_full((dt,),float('nan')));continue
            maximum=torch.stack([p[0] for p in parts]).max();masses=query.new_zeros(e)
            pools=source_value.new_zeros((e,source_value.shape[-1]));native_mass=query.new_zeros(());native_pool=query.new_zeros(dt)
            for m,z,p,nz,nv in parts:
                factor=(m-maximum).exp()
                if z is None:native_mass=native_mass+factor*nz;native_pool=native_pool+factor*nv
                else:masses=masses+factor*z;pools=pools+factor*p
            numerator=native_pool+torch.einsum('es,esd->d',pools,value_maps[head])+(masses[:,None]*value_bias[head]).sum(0)
            outputs.append(numerator/(masses.sum()+native_mass))
        result.append(torch.stack(outputs))
    return torch.stack(result)[None]
