"""Differentiable mapper mechanisms and bounded prefix capture.

No model loading, downloads, fitting or jobs occur on import. Existing source
files stay frozen; this study declares its task/data/objective adaptations.
"""
from contextlib import contextmanager
import math
import torch
from torch import nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from cis6200_llm_research.handoff import baselines,models

def require(value,message):
    if not value:raise ValueError(message)

def body_positions(row,tokenizer,maximum=512):
    ids=row['prefix_ids'];text=tokenizer.decode(ids,skip_special_tokens=False)
    start=text.find(row['context_text']);require(start>=0,'Document not found in exact prefix render')
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    require(encoded['input_ids']==ids,'Offset tokenization differs from saved prefix')
    end=start+len(row['context_text'])
    eligible=[i for i,(a,b) in enumerate(encoded['offset_mapping']) if b>a and b>start and a<end]
    require(eligible,'No document body positions')
    if len(eligible)<=maximum:return eligible
    return [eligible[round(i*(len(eligible)-1)/(maximum-1))] for i in range(maximum)]

@contextmanager
def projection_capture(model,selected=None,cpu=True):
    """Capture exact raw K, post-norm/pre-RoPE K and V; restore hooks always."""
    layers=model.model.layers;heads=model.config.num_key_value_heads;dim=model.config.head_dim
    chunks=[{'raw_k':[],'key':[],'value':[]} for _ in layers];handles=[];offset=[0]
    def hook(layer,kind):
        def collect(module,args,out):
            x=out.detach().reshape(out.shape[0],out.shape[1],heads,dim).transpose(1,2)
            if selected is not None:
                local=[p-offset[0] for p in selected if offset[0]<=p<offset[0]+out.shape[1]]
                if not local:return
                x=x.index_select(2,torch.tensor(local,device=x.device))
            chunks[layer][kind].append(x.to('cpu') if cpu else x)
        return collect
    try:
        for i,layer in enumerate(layers):
            for name,module in [('raw_k',layer.self_attn.k_proj),('key',layer.self_attn.k_norm),('value',layer.self_attn.v_proj)]:
                handles.append(module.register_forward_hook(hook(i,name)))
        yield chunks,offset
    finally:
        for handle in handles:handle.remove()

@torch.no_grad()
def capture_prefix(model,ids,selected=None,cpu=True,chunk_size=4096):
    require(ids and (selected is None or (selected==sorted(set(selected)) and selected[0]>=0 and selected[-1]<len(ids))),
            'Invalid capture IDs/positions')
    cache=DynamicCache()
    with projection_capture(model,selected,cpu) as (chunks,offset):
        for start in range(0,len(ids),chunk_size):
            offset[0]=start
            out=model.model(torch.tensor([ids[start:start+chunk_size]],device=model.device),past_key_values=cache,use_cache=True)
            cache=out.past_key_values
    features=[{kind:torch.cat(parts,dim=2) for kind,parts in layer.items()} for layer in chunks]
    del cache,out
    return features

def as_content(features):
    return tuple((x['key'],x['value']) for x in features)

def as_raw(features):
    return tuple((x['raw_k'],x['value']) for x in features)

class HeadwiseKV(nn.Module):
    """Same-layer bias-free maps of pre-key-normalization K and raw V."""
    representation='raw'
    def __init__(self,layers=28,heads=8,dim=128):
        super().__init__();self.layers=layers;self.heads=heads;self.dim=dim
        self.weights=nn.ParameterList([nn.Parameter(torch.eye(dim).expand(heads,dim,dim).clone()) for _ in range(2*layers)])
    @property
    def spec(self):return {'layers':self.layers,'heads':self.heads,'dim':self.dim,'representation':'raw','bias':False}
    def forward(self,raw,source,target):
        phases=models.rope_phases(target,raw[0][0].shape[-2]);result=[]
        for layer,(rk,rv) in enumerate(raw):
            projected=[]
            for side,x in enumerate((rk,rv)):
                projected.append(torch.bmm(x[0],self.weights[2*layer+side])[None])
            key=target.model.layers[layer].self_attn.k_norm(projected[0])
            result.append((models.rotate(key,phases).to(target.dtype),projected[1].to(target.dtype)))
        return tuple(result)

class CacheLinkQA(baselines.CacheLink):
    """Same residual architecture, immutable shared base without a deep copy."""
    representation='ordinary'
    def __init__(self,base,stem_width=256,fusion_width=512):
        nn.Module.__init__(self)
        require(base.layout=='dense','CacheLink needs full-head affine base')
        self.base=base.requires_grad_(False);self.stem_width=stem_width;self.fusion_width=fusion_width
        self.stems_k,self.stems_v,self.fusions,self.heads_k,self.heads_v=(nn.ModuleList() for _ in range(5))
        for w in base.weights[::2]:
            din,dout=w.shape[-2:]
            self.stems_k.append(nn.Linear(din,stem_width));self.stems_v.append(nn.Linear(din,stem_width))
            self.fusions.append(nn.Linear(2*stem_width,fusion_width))
            for heads in (self.heads_k,self.heads_v):
                head=nn.Linear(fusion_width,dout,bias=False);nn.init.zeros_(head.weight);heads.append(head)

def readonly_mount(cache):
    """Bind existing tensors directly; constructor-with-data would copy them.

    This study pins Transformers4.57.1's DynamicLayer fields. Later updates
    rebind concatenated tensors, leaving the caller's prefix/autograd intact.
    """
    result=DynamicCache()
    for key,value in cache:
        require(key.shape==value.shape and key.device==value.device and key.dtype==value.dtype,
                'Full-attention paired prefix tensors required')
        layer=DynamicLayer();layer.keys=key;layer.values=value
        layer.dtype=key.dtype;layer.device=key.device;layer.is_initialized=True
        result.layers.append(layer)
    return result

def continue_tokens(model,ids,cache=None,keep=0):
    n=0 if cache is None else cache[0][0].shape[-2]
    kwargs={'input_ids':torch.tensor([ids],dtype=torch.long,device=model.device),'use_cache':True,
            'position_ids':torch.arange(n,n+len(ids),device=model.device)[None],
            'cache_position':torch.arange(n,n+len(ids),device=model.device),
            'attention_mask':torch.ones(1,n+len(ids),device=model.device,dtype=torch.long),'logits_to_keep':keep}
    if cache is not None:kwargs['past_key_values']=readonly_mount(cache)
    return model(**kwargs)

def boundary(row,raw=False):
    p,q=row['prefix_ids'],row['suffix_ids']
    require(p and q,'Nonempty document/question required')
    return (p[:-1],p[-1:]+q) if raw else (p,q)

def objective(mapper,a,b,row,source,teacher_probs=None,kl_weight=.1,kl_only=False):
    _,suffix=boundary(row,isinstance(mapper,HeadwiseKV));gold=row['gold_ids']
    mapped=mapper(source,a,b)
    out=continue_tokens(b,suffix+gold[:-1],mapped,keep=len(gold));logits=out.logits
    require(logits.shape[1]==len(gold),'Wrong scored answer/EOS positions')
    labels=torch.tensor([gold],device=b.device)
    ce=nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1))
    kl=torch.zeros((),device=b.device)
    if teacher_probs is not None:
        require(logits.shape==teacher_probs.shape,'Teacher/student scored positions mismatch')
        kl=nn.functional.kl_div(logits.float().log_softmax(-1),teacher_probs.detach(),reduction='none').sum(-1).mean()
    require(not kl_only or teacher_probs is not None,'KL-only objective requires teacher')
    return (kl if kl_only else ce+kl_weight*kl),ce,kl

@torch.no_grad()
def generate(mapper,a,b,row,source,tokenizer,cap=64):
    _,suffix=boundary(row,isinstance(mapper,HeadwiseKV));mapped=mapper(source,a,b)
    out=continue_tokens(b,suffix,mapped,keep=1);tokens=[]
    for i in range(cap):
        token=int(out.logits[0,-1].argmax());tokens.append(token)
        if token in {151645,151643} or i+1==cap:break
        n=out.past_key_values.get_seq_length()
        out=b(input_ids=torch.tensor([[token]],device=b.device),past_key_values=out.past_key_values,
              use_cache=True,cache_position=torch.tensor([n],device=b.device),
              attention_mask=torch.ones(1,n+1,device=b.device,dtype=torch.long),logits_to_keep=1)
    return {'case_id':row['example_id'],'answer':tokenizer.decode(tokens,skip_special_tokens=True).strip(),'token_ids':tokens}

