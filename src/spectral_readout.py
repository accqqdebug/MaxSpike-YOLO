import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou

def descriptors(event,b):
    if not len(b):return event.new_empty((0,40))
    t,c,h,w=event.shape
    axis=torch.linspace(-.7,.7,16,device=b.device)
    yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    wh=(b[:,2:]-b[:,:2]).clamp_min(2)
    xy=(b[:,:2]+b[:,2:])[:,None,None]/2+wh[:,None,None]*torch.stack((xx,yy),-1)
    grid=2*(xy+.5)/b.new_tensor([w,h])-1
    fields=event.float().reshape(t,2,c//2,h,w).sum(2)
    frames=torch.stack([fields[:(t+1)//2].mean(0),fields[(t+1)//2:].mean(0)]).flatten(0,1).log1p()
    patches=F.grid_sample(frames[None].expand(len(b),-1,-1,-1),grid,align_corners=False)
    spatial=F.avg_pool2d(patches,8).flatten(1)
    taper=torch.hann_window(16,periodic=False,device=b.device)
    z=torch.fft.rfft2((patches-patches.mean((-2,-1),keepdim=True))*taper[:,None]*taper[None,:],norm='ortho')
    fy=torch.fft.fftfreq(16,device=b.device)[:,None].abs()
    fx=torch.fft.rfftfreq(16,device=b.device)[None,:]
    r=(fy**2+fx**2).sqrt()
    bands=[(r>0)&(r<=.16),(r>.16)&(r<=.32),(r>.32)&(fx>=fy),(r>.32)&(fx<fy)]
    energy=z.abs().square()
    cross=z[:,:2]*z[:,2:].conj()
    features=[spatial]+[energy[:,:,mask].mean(-1).log1p() for mask in bands]
    features.extend((cross[:,:,mask].real.mean(-1)/cross[:,:,mask].abs().mean(-1).clamp_min(1e-6)).clamp(-1,1) for mask in bands)
    return torch.cat(features,1)

def inputs(det,event,short):
    b=det['boxes'].float();s=det['scores'].float().clamp(.00001,.99999);c=det['labels'].long()
    wh=(b[:,2:]-b[:,:2]).clamp_min(1)
    shape=b.new_tensor([304,240])
    base=torch.cat([s.logit()[:,None],(b[:,:2]+b[:,2:])/(2*shape),(wh/shape).log(),(wh[:,0]/wh[:,1]).log()[:,None],c[:,None].float()],1)
    if len(b):
        iou=box_iou(b,b);iou.fill_diagonal_(0)
        rivals=(c[:,None]==c[None,:])&(iou>.15)
        base=torch.cat([base,iou.max(1).values[:,None],(rivals*s[None,:]).max(1).values[:,None]],1)
    else:base=base.new_empty((0,9))
    return base,descriptors(event,b),descriptors(short,b)

class SpectralReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(89,48),nn.SiLU(),nn.Linear(48,10))
        nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
    def forward(self,x,c):
        v=self.mlp(x).view(-1,2,5)
        return v[torch.arange(len(c),device=c.device),c]
