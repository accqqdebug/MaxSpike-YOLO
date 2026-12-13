import torch
from torch.nn import functional as F

def proposal_evidence(event,short,proposals):
    # Short/long PLIF-like leaky integration over the same labelled instant.
    def charges(frames):
        slow=fast=0.
        for frame in frames:
            current=frame.float().abs().sum(0).log1p()
            fast=fast+.65*(current-fast)
            slow=slow+.18*(current-slow)
        return fast,slow
    f,s=charges(event);u,v=charges(short)
    maps=torch.stack([f,s,u,v])
    h,w=maps.shape[-2:];total=F.pad(maps.cumsum(1).cumsum(2),(1,0,1,0))
    def mass(boxes,scale):
        mid=(boxes[:,:2]+boxes[:,2:])*.5
        rad=(boxes[:,2:]-boxes[:,:2]).clamp_min(1)*(.5*scale)
        lo=(mid-rad).floor().long();hi=(mid+rad).ceil().long()
        x=lo[:,0].clamp(0,w);y=lo[:,1].clamp(0,h);X=hi[:,0].clamp(0,w);Y=hi[:,1].clamp(0,h)
        n=((X-x)*(Y-y)).clamp_min(1)
        count=(total[:,Y,X]-total[:,Y,x]-total[:,y,X]+total[:,y,x]).T.clamp_min(0)
        return count,n[:,None]
    result=[]
    for group in proposals:
        b=group[0].to(event.device)
        a,n=mass(b,1.);surround,N=mass(b,1.5)
        mean=a/n;ring=(surround-a).clamp_min(0)/(N-n).clamp_min(1)
        contrast=(mean-ring)/(mean+ring+.01)
        result.append(torch.cat((mean.log1p(),contrast),1).to(group[0].device))
    return result
