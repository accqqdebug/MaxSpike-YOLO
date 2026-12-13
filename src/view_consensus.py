import torch
from torchvision.ops import box_iou,batched_nms
from spectral_readout import descriptors
@torch.no_grad()
def candidates(det,views,long,short,retained_features=None):
    # Each view was remapped by the detector into the original GEN1 coordinate system.
    boxes=[];scores=[];cats=[];sources=[]
    for i,row in enumerate(views):
        b,p,c,edge=row[:4]
        wh=b[:,2:]-b[:,:2]
        mask=(p>.008)&(wh.min(1).values>=18)&(wh.square().sum(1)>=26**2)
        boxes.append(b[mask]);scores.append(p[mask]*edge[mask]);cats.append(c[mask]);sources.append(torch.full_like(c[mask],i))
    b,p,c,source=map(torch.cat,(boxes,scores,cats,sources))
    # Keep the existing predictions as seeds, and separate unmatched same-class proposals.
    old=det['boxes'];label=det['labels'];prior=det['scores'];nc=len(p)
    if retained_features is not None:
        k=torch.empty(0,dtype=torch.long,device=b.device)
    elif len(b):
        new=torch.ones(len(b),device=b.device,dtype=torch.bool)
        if len(old):new=((box_iou(b,old)*(c[:,None]==label)).amax(1)<.40)
        k=torch.where(new)[0];k=k[batched_nms(b[k],p[k],c[k],.45)[:24]]
    else:k=torch.empty(0,dtype=torch.long,device=b.device)
    seeds=torch.cat((old,b[k]));cl=torch.cat((label,c[k]));baseline=torch.cat((prior,p[k]))
    if not len(seeds):return seeds,cl,baseline,seeds,baseline.new_empty(0,17)
    strength=[];agree=[];proposals=[]
    for i in range(len(views)):
        keep=source==i
        if not keep.any():
            strength.append(torch.zeros_like(baseline));agree.append(torch.zeros_like(baseline));proposals.append(seeds);continue
        bi=b[keep];pr=p[keep]
        ov=box_iou(seeds,bi)*(cl[:,None]==c[keep])
        merit=ov.square()*pr[None,:].clamp_min(.001).sqrt()
        a=merit.argmax(1);ix=torch.arange(len(seeds),device=b.device)
        overlap=ov[ix,a];agree.append(overlap);strength.append(pr[a]*(overlap>.38));proposals.append(bi[a])
    a=torch.stack(agree,1);z=torch.stack(strength,1);bb=torch.stack(proposals,1)
    weight=z*a.square();w=weight/(weight.sum(1,keepdim=True).clamp_min(1e-7))
    mean=(bb*w[:,:,None]).sum(1);mean=torch.where((weight.sum(1)>0)[:,None],mean,seeds)
    wh=(seeds[:,2:]-seeds[:,:2]).clamp_min(2)
    spread=(((bb-mean[:,None]).abs()/wh.repeat(1,2)[:,None])*w[:,:,None]).sum(1).mean(1)
    dl,ds=retained_features if retained_features is not None else (descriptors(long,seeds),descriptors(short,seeds))
    amp=dl[:,16:32].reshape(-1,4,4).mean(2)
    alt=ds[:,16:32].reshape(-1,4,4).mean(2)
    fh=amp[:,2:].sum(1)/amp.sum(1).clamp_min(.001)
    drift=(amp-alt).abs().sum(1)/(amp+alt).sum(1).clamp_min(.001)
    peak=z.max(1).values
    x=torch.stack((baseline.clamp(1e-6,1-1e-6).logit(),cl.float(),(wh[:,0]/304).log(),(wh[:,1]/240).log(),
                   (a>.50).float().mean(1),(a>.75).float().mean(1),peak,z.mean(1),w.mul(a).sum(1),spread,
                   (z>.05).float().mean(1),dl[:,:16].mean(1),fh,drift,dl[:,32:].mean(1),amp[:,0],amp[:,3]),1)
    return seeds,cl,baseline,mean,x
