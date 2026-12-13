import torch
from torchvision.ops import box_iou

def view_support(det, views):
    """Match at most one same-class proposal per view in image coordinates."""
    b=det['boxes']; n=len(b)
    if not n:
        return b.new_zeros(0,12), b.clone()
    center=(b[:,:2]+b[:,2:])*.5
    parts=[]
    for vb,vs,vl,border,window,*_ in views:
        visible=((center>=window[0,:2])&(center<window[0,2:])).all(1)
        if len(vb):
            overlap=box_iou(b,vb).masked_fill(det['labels'][:,None]!=vl[None,:],-1)
            iou,ix=overlap.max(1)
            ok=(iou>=.40)&visible
            parts.append((visible,ok,iou.clamp_min(0),vs[ix],border[ix],vb[ix]))
        else:
            zero=b.new_zeros(n)
            parts.append((visible,visible&False,zero,zero,zero,b))
    visible,ok,iou,score,border,boxes=[torch.stack(v,1) for v in zip(*parts)]
    count=ok.sum(1).clamp_min(1)
    def avg(x):
        return (x*ok).sum(1)/count
    weight=(score*border*iou.square()*ok).clamp_min(0)
    total=weight.sum(1)
    # Use coordinate-wise weighted medians, limiting the influence of truncated crops.
    ordered,order=boxes.sort(1)
    w=weight[:,:,None].expand_as(boxes).gather(1,order)
    mid=(w.cumsum(1)<total[:,None,None]*.5).sum(1).clamp_max(boxes.shape[1]-1)
    median=ordered.gather(1,mid[:,None,:]).squeeze(1)
    median=torch.where((total>0)[:,None],median,b)
    span=(b[:,2:]-b[:,:2]).clamp_min(1).repeat(1,2)
    dispersion=((boxes-median[:,None,:]).abs()/span[:,None,:]).mean(2)
    features=torch.stack((ok.sum(1)/visible.sum(1).clamp_min(1),ok.float().mean(1),
                          avg(iou),avg(score),avg(border),avg(dispersion),score.masked_fill(~ok,0).amax(1),
                          avg((score-avg(score)[:,None]).abs()),ok[:,0].float(),iou[:,0]*ok[:,0],
                          ok[:,1].float(),iou[:,1]*ok[:,1]),1)
    return features,median
