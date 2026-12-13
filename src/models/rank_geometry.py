"""Event-appearance readouts on the filtered, frozen GEN1 0076 proposals."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align, box_iou

from models.window_task_head import WindowTaskHead
from models.foreground_refinement import shift_score, paired_iou
from models.postfusion_head import projection
from models.SSD_utils import filter_boxes


POLICIES=('ped_rank','ped_quality','both_rank','ped_center','ped_joint')
FEATURES=('orientation','stripes','surround','contrast','all')

def recipe(n):
    if 120<=n<130:
        return 'density', POLICIES[(n-120)%5], n>=125
    if 130<=n<140:
        return FEATURES[(n-130)//2], ('ped_rank','ped_quality')[(n-130)%2], True
    if 140<=n<150:
        return 'all', ('car_width','ped_height','both_center','ped_scale','quality_box',
                       'both_rank','both_quality','safe_rank','safe_joint','bidirectional')[n-140], True
    raise ValueError(n)


def appearance(image,boxes):
    """The sum over event bins does not require equal polarity or time-bin ordering."""
    img=image.float().reshape(-1,*image.shape[-2:]).sum(0).log1p()
    gx=F.pad((img[:,1:]-img[:,:-1]).abs(),(0,1))
    gy=F.pad((img[1:]-img[:-1]).abs(),(0,0,0,1))
    maps=torch.stack((img,gx,gy))[None]
    wh=(boxes[:,2:]-boxes[:,:2]).clamp_min(1)
    def pool(pad):
        roi=torch.cat((boxes[:,:2]-pad*wh,boxes[:,2:]+pad*wh),1)
        return roi_align(maps,[roi],(6,6),sampling_ratio=3,aligned=True)
    inner=pool(0.)
    outer=pool(.35)
    scale=.04+outer.abs().mean((2,3),keepdim=True)
    inner=inner/scale
    outer=outer/scale
    den=inner[:,0]
    orient=(inner[:,1]-inner[:,2])/(1+inner[:,1]+inner[:,2])
    stripes=torch.cat((den.mean(1),den.mean(2),inner[:,1].mean(1),inner[:,2].mean(2)),1)
    spatial=torch.cat((wh.log()/5,boxes[:,:2]/boxes.new_tensor((img.shape[1],img.shape[0])),
                       scale.flatten(1).log()/3),1)
    return (den.flatten(1),orient.flatten(1),stripes,outer[:,0].flatten(1),
            (inner[:,0]-outer[:,0]).flatten(1),spatial)


class RankGeometryHead(nn.Module):
    uses_neck=uses_views=uses_recovery=uses_raw_events=True

    def __init__(self,n):
        super().__init__()
        self.feature,self.policy,_=recipe(n)
        self.base=WindowTaskHead(76).requires_grad_(False)
        dims={'density':36,'orientation':36,'stripes':24,'surround':36,'contrast':36,'all':168}
        size=dims[self.feature]+7
        self.foreground=nn.ModuleList(projection(size,1) for _ in range(2))
        self.quality=nn.ModuleList(projection(size,1) for _ in range(2))
        self.geometry=nn.ModuleList(projection(size,2) for _ in range(2))

    def active(self,c):
        p=self.policy
        scoring=p in ('both_rank','both_quality','safe_rank','safe_joint','bidirectional') or (c==1 and p in ('ped_rank','ped_quality','ped_joint','quality_box'))
        locating=p in ('both_center','safe_joint','bidirectional') or (c==1 and p in ('ped_center','ped_height','ped_joint','ped_scale','quality_box')) or (c==0 and p=='car_width')
        quality=p in ('both_quality','ped_quality','ped_joint','quality_box','safe_joint','bidirectional')
        return scoring,locating,quality

    def read(self,det,features,shape,details=False):
        b,s,c=(det[k] for k in ('boxes','scores','labels'))
        pieces=features[:-1]
        idx=('density','orientation','stripes','surround','contrast')
        block=torch.cat(pieces,1) if self.feature=='all' else pieces[idx.index(self.feature)]
        x=torch.cat((block,features[-1]),1)
        scores=s.clone();boxes=b.clone();aux=[]
        for cat in (0,1):
            m=c==cat;f=x[m];old=s[m];bb=b[m]
            fg=self.foreground[cat](f).flatten()
            qual=self.quality[cat](f).flatten()
            step=self.geometry[cat](f).tanh()
            rank,loc,q_used=self.active(cat)
            trust=torch.ones_like(old)
            if self.policy in ('safe_rank','safe_joint','bidirectional'):
                trust=(1-old.square()).clamp_min(.05)
            if rank:
                delta=1.8*(fg/2).tanh()
                if q_used:delta=delta+.48*(qual/2).tanh()
                scores[m]=shift_score(old,trust*delta)
            if loc:
                wh=(bb[:,2:]-bb[:,:2]).clamp_min(1)
                if self.policy=='car_width':
                    v=torch.stack((step[:,0]*wh[:,0],old*0),1)
                    shift=torch.cat((-v,v),1)
                elif self.policy in ('ped_scale','ped_height'):
                    v=step*wh
                    if self.policy=='ped_height':v=torch.stack((old*0,v[:,1]),1)
                    shift=torch.cat((-v,v),1)
                else:
                    shift=(step*wh).repeat(1,2)
                gain=.045 if self.policy not in ('safe_joint','bidirectional') else .025
                if self.policy in ('quality_box','bidirectional'):
                    gain=gain*(.25+.75*qual.detach().sigmoid()[:,None])
                if self.policy=='bidirectional':gain=gain*fg.detach().sigmoid()[:,None]
                limit=b.new_tensor((shape[1],shape[0],shape[1],shape[0]))
                moved=bb+gain*shift
                boxes[m]=bb+(moved.clamp_min(0).minimum(limit)-bb.clamp_min(0).minimum(limit))
            aux.append((fg,qual))
        out=dict(boxes=boxes,scores=scores,labels=c)
        return (out,aux) if details else out

    def forward(self,det,ev,shape):
        with torch.no_grad():
            parent=filter_boxes(self.base.read(self.base.encode(det,ev[:-1],shape)))
            feat=appearance(ev[-1][1],parent['boxes'])
        return self.read(parent,feat,shape)

    def objective(self,det,feat,q,truth,shape):
        out,aux=self.read(det,feat,shape,True)
        terms=[]
        for cat,(fg,quality) in enumerate(aux):
            m=det['labels']==cat
            rank,loc,q_used=self.active(cat)
            target=q[m];pos=target>=.5;bg=target<.2
            if rank:
                if pos.any():terms.append(.4*F.softplus(-fg[pos]).mean())
                if bg.any():terms.append(.4*F.softplus(fg[bg]).mean())
                if pos.any() and bg.any():
                    negatives=fg[bg].topk(min(32,int(bg.sum()))).values
                    terms.append(F.softplus(.3+negatives[None,:]-fg[pos,None]).mean())
            good=target>=.35
            if loc and good.any():
                bb=out['boxes'][m][good];tt=truth[m][good]
                fit=paired_iou(bb,tt)
                terms.append((1-fit+.7*(target[good]-fit).relu()).mean())
            if q_used and (rank or loc) and good.any():
                iou=paired_iou(out['boxes'][m][good].detach(),truth[m][good])
                pred=quality[good]
                terms.append(F.binary_cross_entropy_with_logits(pred,((iou-.35)/.6).clamp(0,1)))
                gap=iou[:,None]-iou[None,:]
                pick=gap>.15
                if pick.any():terms.append(.3*F.softplus(.15-pred[:,None]+pred[None,:])[pick].mean())
        return self.foreground[0][-1].weight.reshape(-1)[:0].sum()+(torch.stack(terms).mean() if terms else 0.)

    def loss(self,samples,shape):
        terms=[]
        for det,gt,ev in samples:
            with torch.no_grad():
                b=filter_boxes(self.base.read(self.base.encode(det,ev[:-1],shape)))
                f=appearance(ev[-1][1],b['boxes'])
                q,t=targets(b,gt)
            terms.append(self.objective(b,f,q,t,shape))
        return torch.stack(terms).mean()


def targets(d,gt):
    b=d['boxes'];q=b.new_zeros(len(b));t=b.clone()
    for cat in (0,1):
        mask=d['labels']==cat;truth=gt['boxes'][gt['labels']==cat]
        if mask.any() and len(truth):
            v,i=box_iou(b[mask],truth).max(1);q[mask]=v;t[mask]=truth[i]
    return q,t

# Classification weights precede localization weights in each routing row.
# Columns correspond to the unchanged parent, density specialist, orientation
# specialist, and the bidirectional head respectively.
ROUTES=(
    ((1.,0.,0.,0.),(1.,0.,0.,0.)),
    ((0.,1.,0.,0.),(.75,.25,0.,0.)),
    ((0.,0.,1.,0.),(1.,0.,0.,0.)),
    ((.25,.5,.25,0.),(1.,0.,0.,0.)),
    ((.25,.5,.25,0.),(.75,.25,0.,0.)),
    ((.25,.35,.2,.2),(.70,.2,0.,.10)),
    ((0.,0.,0.,1.),(0.,0.,0.,1.)),
)

def blend(proposals,weights):
    cats=proposals[0]['labels']
    result={'labels':cats}
    for k,field in enumerate(('scores','boxes')):
        values=torch.stack([p[field] for p in proposals],1)
        coef=weights[cats,k]
        if k:coef=coef.unsqueeze(-1)
        result[field]=(values*coef).sum(1)
    return result


class RankGeometryFusion(RankGeometryHead):
    def __init__(self):
        super().__init__(149)
        self.specialists=nn.ModuleList([RankGeometryHead(124),RankGeometryHead(130)])
        for model in self.specialists:
            model.base=nn.Identity()
        self.register_buffer('mix',torch.tensor([ROUTES[-1],ROUTES[-1]]))

    def read(self,det,features,shape,details=False):
        if details:
            return super().read(det,features,shape,details=True)
        predictions=[det,*[m.read(det,features,shape) for m in self.specialists],
                     super().read(det,features,shape)]
        return blend(predictions,self.mix)
