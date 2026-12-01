"""Training-memory implementation only; inference uses the ordinary mapper."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from cis6200_llm_research.handoff import models
from baseline_quality_cost.mechanisms import CacheLinkQA

class CheckpointedCacheLinkQA(CacheLinkQA):
    """Recompute source concatenations/MLP intermediates rather than retain them."""
    def from_content(self,content,source,target):
        if not torch.is_grad_enabled():return super().from_content(content,source,target)
        n=content[0][0].shape[-2];phases=models.rope_phases(target,n);result=[]
        for layer_index in range(len(self.base.supports)):
            def layer_forward(_device_anchor,index=layer_index):
                xk,xv=(self.base.features(content,index,i).to(self.stems_k[index].weight)[0] for i in (0,1))
                zk,zv=F.gelu(self.stems_k[index](xk)),F.gelu(self.stems_v[index](xv))
                fused=F.gelu(self.fusions[index](torch.cat([zk,zv],-1)))
                bk,bv=self.base.raw_layer(content,index)
                dk=self.heads_k[index](fused).reshape(1,n,self.base.heads,self.base.dim).transpose(1,2)
                dv=self.heads_v[index](fused).reshape(1,n,self.base.heads,self.base.dim).transpose(1,2)
                return models.rotate(bk+dk,phases).to(target.dtype),(bv+dv).to(target.dtype)
            # Non-reentrant checkpointing supports captured trainable parameters
            # with frozen inputs. The anchor supplies the actual device context.
            result.append(checkpoint(layer_forward,content[0][0],use_reentrant=False,preserve_rng_state=False))
        return tuple(result)
