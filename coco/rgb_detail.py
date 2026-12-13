import torch
from torch import nn
from torch.nn import functional as F

class Detail(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.qkv=nn.Conv2d(channels,72,1,bias=False)
        self.out=nn.Conv2d(24,channels,1,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,x):
        z=x.flatten(0,1)
        q,k,v=self.qkv(z).chunk(3,1)
        high=v-F.avg_pool2d(v,3,1,1,count_include_pad=False)
        def tokens(a):
            return a.flatten(2).transpose(1,2).unsqueeze(1).contiguous()
        q=tokens(q)
        k=tokens(F.avg_pool2d(k,2,2,ceil_mode=True))
        # Retain the signed strongest edge in each local grid cell.
        pos=F.max_pool2d(high,2,2,ceil_mode=True)
        neg=-F.max_pool2d(-high,2,2,ceil_mode=True)
        pooled = torch.where(pos.abs()>=neg.abs(),pos,neg)
        if getattr(self,"balanced_edges",False):
            # Use both lobes when a pooling cell straddles an RGB edge.
            pooled = .5*pooled + .5*(pos.clamp_min(0)+neg.clamp_max(0))
        values=tokens(pooled)
        global_high=F.scaled_dot_product_attention(q,k,values).squeeze(1).transpose(1,2).reshape_as(high)
        if self.training:
            # Penalize cross-step drift in smooth areas of the same RGB image.
            seq=v.reshape(x.size(0),x.size(1),*v.shape[1:])
            drift=seq[1:]-seq[:-1]
            edge=F.adaptive_avg_pool2d(self.image_edge,v.shape[-2:])
            scale=edge.mean((2,3),keepdim=True).clamp_min(1e-3)
            weight=torch.exp(-edge/scale).unsqueeze(0)
            if getattr(self,"object_context",False):
                weight=weight*(1+self.foreground)
                weight=weight/weight.mean().clamp_min(1e-5)
            self.kcl=(weight*F.smooth_l1_loss(drift,torch.zeros_like(drift),reduction='none')).mean()
        return x+self.out(high+global_high).reshape_as(x)
