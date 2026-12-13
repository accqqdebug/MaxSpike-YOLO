"""Preserve vehicle height while allowing class scores to use detached geometry evidence."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou
from models.foreground_refinement import paired_iou, shift_score
from models.postfusion_head import projection
from models.view_decoupled import ViewDecoupledHead


class PrototypeScore(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(34,24),nn.SiLU(),nn.Linear(24,12))
        self.centers=nn.Linear(12,6)
        self.adjust=nn.Linear(1,1)
        nn.init.zeros_(self.centers.bias)
        nn.init.zeros_(self.adjust.weight)
        nn.init.zeros_(self.adjust.bias)

    def forward(self, features):
        embedding=F.normalize(self.encode(features),dim=1)
        sims=6*F.linear(embedding,F.normalize(self.centers.weight,dim=1))+self.centers.bias
        groups=sims.reshape(-1,2,3).logsumexp(2)
        margin=(groups[:,1]-groups[:,0])[:,None]
        return groups,.65*self.adjust(margin).flatten().tanh()


class PrecisionReadout(nn.Module):
    uses_views=True

    def __init__(self,number):
        super().__init__()
        self.parent=ViewDecoupledHead(52).requires_grad_(False)
        self.motion=projection(19,1)
        self.rank=number==54
        if self.rank:
            self.motion.requires_grad_(False)
            self.prototypes=nn.ModuleList(PrototypeScore() for _ in range(2))

    def predict(self,det,evidence,shape):
        with torch.no_grad():
            parent,old,_,_=self.parent.predict(det,evidence,shape)
        event,size,votes,_=evidence
        b,score,label=(parent[k] for k in ('boxes','scores','labels'))
        car=label==0
        extent=(old[:,2:]-old[:,:2]).clamp_min(1).repeat(1,2)
        delta=b-old
        # Keep the learned vertical translation, discard the change in vehicle height.
        dy=(delta[:,1]+delta[:,3])*.5
        direction=torch.stack((delta[:,0],dy,delta[:,2],dy),1)
        features=torch.cat((votes,size,score[:,None],direction/extent),1)
        gain=.5*self.motion(features[car]).flatten().tanh()
        corrected=b.clone()
        corrected[car]=old[car]+(1+gain[:,None])*direction[car]
        scores=score.clone()
        logits=score.new_zeros((len(score),2))
        if self.rank:
            core=event[:,:,1:4,1:4]
            mean=core.mean((-2,-1))
            edges=torch.stack((core[:,:,:,0].mean(-1),core[:,:,:,-1].mean(-1),
                               core[:,:,0,:].mean(-1),core[:,:,-1,:].mean(-1)),2)
            descriptor=torch.cat((features,(edges-mean[:,:,None]).flatten(1),mean),1).detach()
            for c,head in enumerate(self.prototypes):
                m=label==c
                logits[m],shift=head(descriptor[m])
                scores[m]=shift_score(score[m],shift)
        return dict(boxes=corrected,scores=scores,labels=label),old[car],direction[car],gain,logits

    def forward(self,det,evidence,shape):
        return self.predict(det,evidence,shape)[0]

    def loss(self,samples,shape):
        terms=[]; buckets=[[[],[]],[[],[]]]
        for det,gt,ev in samples:
            out,old,direction,gain,logits=self.predict(det,ev,shape)
            for c in range(2 if self.rank else 1):
                sel=out['labels']==c
                b=out['boxes'][sel].detach()
                if not len(b):continue
                truth=gt['boxes'][gt['labels']==c]
                quality=b.new_zeros(len(b))
                if len(truth):
                    iou=box_iou(b,truth)
                    quality,owner=iou.max(1)
                if not self.rank:
                    if not len(truth):continue
                    # One geometry target per object prevents a dense cluster dominating the fit.
                    best,idx=iou.max(0); candidates=idx[best>=.40].unique()
                    valid=candidates[direction[candidates].abs().amax(1)>1.e-4]
                    if not len(valid):continue
                    start=old[valid]; move=direction[valid]; target=truth[owner[valid]]
                    grid=b.new_tensor([0.,-.50,-.25,.25,.50])
                    q=torch.stack([paired_iou(start+(1+k)*move,target) for k in grid],1)
                    best,k=q.max(1)
                    optimal=torch.where(best>q[:,0]+.001,grid[k],torch.zeros_like(best))
                    terms.append(F.smooth_l1_loss(gain[valid],optimal,beta=.10))
                else:
                    prob=out['scores'][sel].clamp(1.e-6,1-1.e-6)
                    features=torch.cat((logits[sel],prob.logit()[:,None]),1)
                    if len(truth):
                        best,idx=iou.max(0)
                        buckets[c][1].append(features[idx[best>=.5].unique()])
                    buckets[c][0].append(features[quality<.20])
        for neg,pos in buckets:
            if not neg:continue
            bg=torch.cat(neg)
            fg=torch.cat(pos) if pos else bg[:0]
            if len(bg):bg=bg[bg[:,2].topk(min(len(bg),max(4,2*len(fg)))).indices]
            for group,y in ((bg,0),(fg,1)):
                if len(group):
                    terms.append(.3*F.cross_entropy(group[:,:2],torch.full_like(group[:,2],y,dtype=torch.long)))
            if len(bg) and len(fg):
                terms.append(F.softplus(.35+bg[None,:,2]-fg[:,None,2]).mean())
        zero=next(p for p in self.parameters() if p.requires_grad).reshape(-1)[:0].sum()
        return zero+(torch.stack(terms).mean() if terms else 0.)
