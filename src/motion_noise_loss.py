"""Training-only motion/noise KCL for the GEN1 0124 RankGeometryHead.
Use frozen 0076 proposals and a frozen 0124 teacher. Average the returned
per-image term over the training minibatch; the screened multiplier is 0.5.
No module or event warp is needed at inference.
"""
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align
from models.rank_geometry import appearance,targets
if __package__:
    from .shiba_kcl import choose,ranking,density
else:
    from shiba_kcl import choose,ranking,density

@torch.no_grad()
def motion_support(events, b):
    span=(b[:,2:]-b[:,:2]).clamp_min(1)
    roi=torch.cat((b[:,:2]-.3*span,b[:,2:]+.3*span),1)
    count=events.float().reshape(len(events),2,-1,*events.shape[-2:]).sum(2)
    patches=roi_align(count,[roi]*len(events),24,aligned=True,sampling_ratio=2)
    patches=patches.reshape(len(events),len(b),2,24,24)
    first,gain=choose(patches)
    velocity,_=choose(patches*ranking(patches,first,.6))
    keep=ranking(patches,velocity,.6)
    return patches,first,gain,velocity,keep


@torch.no_grad()
def aligned_planes(patches, keep, velocity):
    from shiba_kcl import selected
    aligned=selected(patches*keep,velocity,ref=2)
    halves=torch.stack((aligned[:2].mean(0),aligned[-2:].mean(0)),dim=1).log1p()
    return (halves/(.05+halves.mean((-2,-1),keepdim=True))).half()


@torch.no_grad()
def teacher_targets(teacher,events,proposals,with_fcbr=False):
    boxes=proposals['boxes'];p=proposals['labels']==1
    planes = None
    full=appearance(events,boxes)
    late=appearance(events[-2:],boxes)
    corr=late[0].new_zeros(late[0].shape)
    reliability=boxes.new_zeros(len(boxes))
    if p.any():
        patches,first,gain,velocity,keep=motion_support(events,boxes[p])
        corr[p]=(density(patches*keep,velocity)-density(patches,first*0)).clamp(-2,2)
        reliability[p]=gain/(gain+.12)
        if with_fcbr:
            planes=aligned_planes(patches,keep,velocity)
    target=teacher.read(proposals,(late[0]+corr,*late[1:]),events.shape[-2:])
    if with_fcbr:
        return full,target,reliability,planes
    return full,target,reliability

def kcl_loss(student,teacher,events,proposals,annotations,with_fcbr=False):
    results = teacher_targets(teacher,events,proposals,with_fcbr=with_fcbr)
    full,target,reliability = results[:3]
    out=student.read(proposals,full,events.shape[-2:])
    q,_=targets(proposals,annotations)
    b=proposals['boxes'];wh=(b[:,2:]-b[:,:2]).clamp_min(1.)
    current=torch.logit(out['scores'].clamp(1e-5,1-1e-5))
    expected=torch.logit(target['scores'].clamp(1e-5,1-1e-5))
    weight=(.05+.95*reliability)*(proposals['labels']==1)
    fg=weight*((q>=.5)|(q<.2))
    xyw=(weight*(q>=.35))[:,None].expand(-1,2)
    cls=F.smooth_l1_loss(current,expected,reduction='none',beta=.2)
    a=(out['boxes'][:,:2]-b[:,:2])/wh;b0=(target['boxes'][:,:2]-b[:,:2])/wh
    loc=F.smooth_l1_loss(20*a,20*b0,reduction='none',beta=.25)
    kcl = (fg*cls).sum()/fg.sum().clamp_min(1)+.5*(xyw*loc).sum()/xyw.sum().clamp_min(1)

    if with_fcbr:
        from fcbr_narrow import annotated_fcbr, readout_fcbr
        planes=results[3]
        if planes is None:
            pedestrians=annotations['boxes'][annotations['labels']==1]
            if len(pedestrians):
                patches,_,_,velocity,keep=motion_support(events,pedestrians)
                return kcl,annotated_fcbr(student,aligned_planes(patches,keep,velocity))
        return kcl,readout_fcbr(student,teacher,proposals,full,q,planes,events.shape[-2:])
    return kcl
