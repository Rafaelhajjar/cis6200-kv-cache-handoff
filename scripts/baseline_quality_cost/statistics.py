"""CPU FP64 streamed sufficient statistics, never complete feature archives."""
import torch

def require(value,message):
    if not value:raise ValueError(message)

class RidgeMoments:
    def __init__(self,groups,din,dout,centered=True):
        self.n=0;self.centered=centered
        self.sx=torch.zeros(groups,din,dtype=torch.float64);self.sy=torch.zeros(groups,dout,dtype=torch.float64)
        self.xx=torch.zeros(groups,din,din,dtype=torch.float64);self.xy=torch.zeros(groups,din,dout,dtype=torch.float64)
        self.yy=torch.zeros(groups,dout,dtype=torch.float64)
    def add(self,x,y):
        x=x.cpu().double();y=y.cpu().double();require(x.shape[:2]==y.shape[:2],'Unpaired regression positions')
        self.n+=x.shape[1];self.sx+=x.sum(1);self.sy+=y.sum(1)
        self.xx+=x.transpose(1,2)@x;self.xy+=x.transpose(1,2)@y;self.yy+=y.square().sum(1)
    def solve(self,penalty=.01,pseudoinverse=False):
        require(self.n>0,'No fitting positions');g=self.xx.clone();cross=self.xy.clone()
        if self.centered:
            g-=self.sx[:,:,None]*self.sx[:,None,:]/self.n
            cross-=self.sx[:,:,None]*self.sy[:,None,:]/self.n
        g=(g+g.transpose(1,2))*.5
        if pseudoinverse:
            vals,vecs=torch.linalg.eigh(g);cut=vals.amax(-1,keepdim=True)*1e-8
            inv=torch.where(vals>cut,vals.clamp_min(1e-300).reciprocal(),0.)
            w=(vecs*inv[:,None,:])@(vecs.transpose(1,2)@cross)
        else:
            g.diagonal(dim1=-2,dim2=-1).add_(penalty);w=torch.linalg.solve(g,cross)
        bias=(self.sy[:,None,:]/self.n-(self.sx[:,None,:]/self.n)@w if self.centered
              else torch.zeros(w.shape[0],1,w.shape[-1],dtype=w.dtype))
        require(torch.isfinite(w).all() and torch.isfinite(bias).all(),'Nonfinite fit')
        # Use original unregularized moments for an exact fitting SSE diagnostic.
        sse=(self.yy-2*(w*self.xy).sum(1)+(w*(self.xx@w)).sum(1)
             -2*bias[:,0,:]*self.sy+2*bias[:,0,:]*(self.sx[:,None,:]@w)[:,0,:]+self.n*bias[:,0,:].square()).sum(-1)
        total=(self.yy-self.sy.square()/self.n).sum(-1)
        return w,bias,{'positions':self.n,'sse':sse.tolist(),'r2':(1-sse/total.clamp_min(1e-30)).tolist()}

class HeadLayerMoments:
    """Matched-head layer scoring for one side; bound to ~0.77GiB at28x8x128."""
    def __init__(self,layers,heads,dim):
        self.layers=layers;self.heads=heads;self.dim=dim;self.n=0
        self.sx=torch.zeros(layers,heads,dim,dtype=torch.float64)
        self.sy=torch.zeros(heads,layers*dim,dtype=torch.float64)
        self.xx=torch.zeros(layers,heads,dim,dim,dtype=torch.float64)
        self.xy=torch.zeros(layers,heads,dim,layers*dim,dtype=torch.float64)
        self.yy=torch.zeros(heads,layers*dim,dtype=torch.float64)
    def add(self,source,target):
        y=torch.cat([p.cpu().double() for p in target],-1);self.n+=y.shape[1]
        self.sy+=y.sum(1);self.yy+=y.square().sum(1)
        for layer,value in enumerate(source):
            x=value.cpu().double();require(x.shape[:2]==y.shape[:2],'Unpaired layer probe')
            self.sx[layer]+=x.sum(1);self.xx[layer]+=x.transpose(1,2)@x
            self.xy[layer]+=x.transpose(1,2)@y
    def scores(self,penalty=.01):
        scores=[];yy=self.yy-self.sy.square()/self.n
        for j in range(self.layers):
            g=self.xx[j]-self.sx[j,:, :,None]*self.sx[j,:,None,:]/self.n
            cross=self.xy[j]-self.sx[j,:,:,None]*self.sy[:,None,:]/self.n
            reg=g+penalty*torch.eye(self.dim,dtype=torch.float64)
            w=torch.linalg.solve(reg,cross)
            residual=yy-2*(w*cross).sum(1)+(w*(g@w)).sum(1)
            sse=residual.reshape(self.heads,self.layers,self.dim).sum(-1)
            total=yy.reshape(self.heads,self.layers,self.dim).sum(-1)
            scores.append(1-sse/total.clamp_min(1e-30))
        return torch.stack(scores) # source,head,target

def dense_features(content,support,kind):
    return torch.cat([content[j][kind][0].transpose(0,1).reshape(1,content[j][kind].shape[-2],-1) for j in support],-1)

