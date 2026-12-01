"""Reuse exact FP64 layer-block moments across overlapping source supports."""
import torch
from baseline_quality_cost.statistics import RidgeMoments

class BlockMoments:
    def __init__(self,layers,heads,dim,supports):
        self.layers,self.heads,self.dim=layers,heads,dim;self.width=heads*dim;self.n=0
        self.supports=supports
        pairs={tuple(sorted((a,b))) for support in supports for a in support for b in support}
        crosses={(s,l) for l,support in enumerate(supports) for s in support}
        self.sx=torch.zeros(layers,self.width,dtype=torch.float64);self.sy=torch.zeros_like(self.sx);self.yy=torch.zeros_like(self.sx)
        self.xx={pair:torch.zeros(self.width,self.width,dtype=torch.float64) for pair in sorted(pairs)}
        self.xy={pair:torch.zeros(self.width,self.width,dtype=torch.float64) for pair in sorted(crosses)}
    def add(self,source,target):
        x=source.cpu().double().permute(0,2,1,3).reshape(self.layers,-1,self.width)
        y=target.cpu().double().permute(0,2,1,3).reshape(self.layers,-1,self.width)
        if x.shape!=y.shape:raise ValueError('Unpaired shared-layer blocks')
        self.n+=x.shape[1];self.sx+=x.sum(1);self.sy+=y.sum(1);self.yy+=y.square().sum(1)
        for (a,b),value in self.xx.items():value.addmm_(x[a].T,x[b])
        for (a,b),value in self.xy.items():value.addmm_(x[a].T,y[b])
    def gram(self,a,b):return self.xx[(a,b)] if a<=b else self.xx[(b,a)].T
    def moments(self,support,target,dense):
        h,d,w=self.heads,self.dim,self.width;k=len(support)
        result=RidgeMoments(1 if dense else h,k*(w if dense else d),w if dense else d)
        result.n=self.n
        if dense:
            result.sx[0].copy_(torch.cat([self.sx[s] for s in support]));result.sy[0].copy_(self.sy[target]);result.yy[0].copy_(self.yy[target])
            for i,a in enumerate(support):
                result.xy[0,i*w:(i+1)*w,:].copy_(self.xy[(a,target)])
                for j,b in enumerate(support):result.xx[0,i*w:(i+1)*w,j*w:(j+1)*w].copy_(self.gram(a,b))
        else:
            for head in range(h):
                sl=slice(head*d,(head+1)*d)
                result.sx[head].copy_(torch.cat([self.sx[s,sl] for s in support]))
                result.sy[head].copy_(self.sy[target,sl]);result.yy[head].copy_(self.yy[target,sl])
                for i,a in enumerate(support):
                    result.xy[head,i*d:(i+1)*d,:].copy_(self.xy[(a,target)][sl,sl])
                    for j,b in enumerate(support):result.xx[head,i*d:(i+1)*d,j*d:(j+1)*d].copy_(self.gram(a,b)[sl,sl])
        return result
    def payload(self):
        return {'layers':self.layers,'heads':self.heads,'dim':self.dim,'n':self.n,'supports':self.supports,
                'sx':self.sx,'sy':self.sy,'yy':self.yy,'xx':self.xx,'xy':self.xy,
                'xx_unique_pairs':len(self.xx),'xy_unique_pairs':len(self.xy)}
