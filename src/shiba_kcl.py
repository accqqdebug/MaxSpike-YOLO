"""GEN1 voxel adaptation of Shiba et al., ICCV 2025. Training-only translational CMax and signal ranking."""
import torch
from torch.nn import functional as F
from torchvision.ops import roi_align

CAND=((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1),(-2,0),(2,0),(0,-2),(0,2))
def translate(a,dx,dy):
    if not dx and not dy:return a
    v=torch.roll(a,(dy,dx),dims=(-2,-1))
    if dx>0:v[...,:dx]=0
    if dx<0:v[...,dx:]=0
    if dy>0:v[...,:dy,:]=0
    if dy<0:v[...,dy:,:]=0
    return v
def warp(a,dx,dy,ref=2):
    return torch.stack([translate(x,(ref-t)*dx,(ref-t)*dy) for t,x in enumerate(a)])
def selected(a,choice,ref=2,sign=1):
    out=torch.zeros_like(a)
    for i,(dx,dy) in enumerate(CAND):
        ids=choice==i
        if ids.any():out[:,ids]=warp(a[:,ids],dx*sign,dy*sign,ref)
    return out
def choose(a):
    scores=[]
    for dx,dy in CAND:
        z=warp(a,dx,dy)[...,4:-4,4:-4]
        # Matched support in different bins. Normalize for retained mass in the common field.
        mass=z.sum((0,2,3,4))
        cross=(z.sum(0).square()-z.square().sum(0)).sum((1,2,3))
        scores.append(cross/(1e-4+mass.square()))
    stack=torch.stack(scores,-1)
    val,index=stack.max(-1)
    return index,((val-stack[:,0])/val.clamp_min(1e-4)).clamp(0,1)
def ranking(a,choice,keep,shuffle=False):
    z=selected(a,choice)
    t,n,c,h,w=z.shape
    # Exclude the contributing time bin. One large isolated voxel cannot support itself.
    support=(z.sum(0,keepdim=True)-z).clamp_min(0)
    support=F.avg_pool2d(support.reshape(t*n,c,h,w),3,1,1).reshape_as(z)
    # Bring the support map back to the grid of each original time bin.
    support=selected(support,choice,sign=-1)
    if shuffle:support=torch.roll(support,(5,7),(-2,-1))
    val=support.permute(1,0,2,3,4).reshape(n,-1)
    mass=a.permute(1,0,2,3,4).reshape(n,-1)
    idx=torch.argsort(val,dim=1,descending=True,stable=True)
    weights=mass.gather(1,idx);budget=mass.sum(1,keepdim=True)*keep
    before=weights.cumsum(1)-weights
    accept=(budget-before).clamp_min(0).minimum(weights)/weights.clamp_min(1e-9)
    return torch.zeros_like(mass).scatter_(1,idx,accept).reshape(n,t,c,h,w).permute(1,0,2,3,4)
def density(a,choice):
    end=selected(a,choice,ref=len(a)-1).sum((0,2)).log1p()[:,None]
    # The 24x24 ROI has 1.6 box spans. The central 15 cells cover the object.
    return F.adaptive_avg_pool2d(end[:,:,4:19,4:19],6).flatten(1)/(.04+end.mean((2,3)))
def versions(a):
    n=a.shape[1];base,rel=choose(a);static=torch.zeros_like(base)
    reverse_index=torch.tensor([CAND.index((-dx,-dy)) for dx,dy in CAND],device=a.device)
    dense0=density(a,static);outputs={}
    outputs['iwe_plain']=density(a,base)-dense0
    for keep,label in ((.8,'80'),(.6,'60')):
        mask=ranking(a,base,keep);active=a*mask
        second,contrast=choose(active)
        joint_mask=ranking(a,second,keep)
        outputs['iwe_joint'+label]=density(a*joint_mask,second)-dense0
        if label=='80':
            outputs['iwe_once']=density(active,base)-dense0
            outputs['iwe_static']=density(a*ranking(a,static,keep),static)-dense0
            rev=reverse_index[second]
            outputs['iwe_reverse']=density(a*ranking(a,rev,keep),rev)-dense0
            outputs['iwe_shuffle']=density(a*ranking(a,second,keep,True),second)-dense0
        else:
            outputs['iwe_static60']=density(a*ranking(a,static,keep),static)-dense0
            rev=reverse_index[second]
            outputs['iwe_reverse60']=density(a*ranking(a,rev,keep),rev)-dense0
            outputs['iwe_shuffle60']=density(a*ranking(a,second,keep,True),second)-dense0
    return outputs,rel
def feature_builder(event,b,f):
    r=b['boxes'];p=b['labels']==1;n=len(r);out={};rel=r.new_zeros(n)
    keys=('iwe_plain','iwe_joint80','iwe_joint60','iwe_once','iwe_static','iwe_reverse','iwe_shuffle','iwe_static60','iwe_reverse60','iwe_shuffle60')
    out={k:r.new_zeros(n,36) for k in keys}
    if not p.any():return out,rel
    bb=r[p];span=(bb[:,2:]-bb[:,:2]).clamp_min(1);bb=torch.cat((bb[:,:2]-.3*span,bb[:,2:]+.3*span),1)
    c=event.float().reshape(len(event),2,-1,*event.shape[-2:]).sum(2)
    a=roi_align(c,[bb]*len(c),(24,24),sampling_ratio=2,aligned=True).reshape(len(c),len(bb),2,24,24)
    methods,confidence=versions(a)
    for k,d in methods.items():out[k][p]=d.clamp(-2.,2.)
    rel[p]=confidence
    return out,rel
def mechanism():
    gen=torch.Generator().manual_seed(340)
    clean=torch.zeros(5,1,2,24,24);texture=torch.rand(2,8,8,generator=gen)
    clean[:,:,:,8:16,7:15]=texture
    clean=torch.stack([translate(v,t-2,0) for t,v in enumerate(clean)])
    noise=(torch.rand(clean.shape,generator=gen)<.07).float()*.8
    a=clean+noise;best,rel=choose(a);keep=ranking(a,best,.8);next_est,_=choose(a*keep)
    signal=float((clean*keep).sum()/clean.sum());background=float((noise*keep).sum()/noise.sum())
    assert CAND[best.item()]==CAND[next_est.item()]==(1,0)
    assert signal>background and abs(float((a*keep).sum()/a.sum())-.8)<1e-4
    return dict(true_dx=1,estimate=CAND[best.item()],reestimate=CAND[next_est.item()],signal_retained=signal,injected_noise_retained=background,total_retained=float((a*keep).sum()/a.sum()))

