"""Score cross-view corroboration; learn localization only along supported box shifts."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou

from models.foreground_refinement import ForegroundRefinement, paired_iou, shift_score
from models.postfusion_head import projection

class ViewDecoupledHead(nn.Module):
    uses_views=True

    def __init__(self, number):
        super().__init__()
        self.base=ForegroundRefinement(47).requires_grad_(False)
        self.verify=nn.ModuleList(projection(15,1) for _ in range(2))
        self.localize=number==52
        if self.localize:
            self.verify.requires_grad_(False)
            self.geometry=nn.ModuleList(projection(19,1) for _ in range(2))

    def predict(self, det, evidence, shape):
        event, size, votes, median=evidence
        with torch.no_grad():
            parent=self.base(det,(event,size),shape)
        old,score,labels=(parent[k] for k in ('boxes','scores','labels'))
        feat=torch.cat((votes,size,score[:,None]),1)
        logits=score.new_zeros(len(score))
        for c,head in enumerate(self.verify):
            sel=labels==c
            logits[sel]=head(feat[sel]).flatten()
        newscore=shift_score(score,.85*logits.tanh())
        span=(old[:,2:]-old[:,:2]).clamp_min(1).repeat(1,2)
        direction=((median-old)/span).clamp(-.12,.12)
        alpha=score.new_zeros(len(score))
        if self.localize:
            for c,head in enumerate(self.geometry):
                sel=labels==c
                predicted=head(torch.cat((feat[sel],direction[sel]),1)).flatten()
                alpha[sel]=predicted
        # Confidence and the number of contributing views control how far a box can move.
        # A singleton has no independent corroboration. The configured detector uses 8 views.
        limit=(.25+.5*newscore.detach())*(votes[:,1]>.18).float()
        displacement=direction*span
        final=old+(alpha.clamp(0,1)*limit)[:,None]*displacement
        return dict(boxes=final,scores=newscore,labels=labels), old, alpha, limit[:,None]*displacement

    def forward(self,det,evidence,shape):
        return self.predict(det,evidence,shape)[0]

    def loss(self,samples,shape):
        positives=[[],[]]; negatives=[[],[]]; losses=[]
        for det,gt,ev in samples:
            out,boxes,alpha,direction=self.predict(det,ev,shape)
            for c in (0,1):
                mask=out['labels']==c
                if not mask.any(): continue
                b=boxes[mask]
                truth=gt['boxes'][gt['labels']==c]
                q=b.new_zeros(len(b))
                if len(truth):
                    overlaps=box_iou(b,truth); q,owner=overlaps.max(1)
                logit=out['scores'][mask].clamp(1e-5,1-1e-5).logit()
                if self.localize:
                    # Compare supported shifts only on incident training frames; negative boxes
                    # receive an explicit zero shift to avoid spending capacity on background.
                    a=alpha[mask]; delta=direction[mask]
                    pos=(q>=.35)&(delta.abs().sum(1)>1e-4)
                    if pos.any():
                        levels=b.new_tensor([0.,.25,.5,.75,1.])
                        target=truth[owner[pos]]
                        candidates=torch.stack([paired_iou(b[pos]+v*delta[pos],target) for v in levels],1)
                        step=candidates.argmax(1)
                        gain=candidates.amax(1)-candidates[:,0]
                        oracle=torch.where(gain>.003,levels[step],torch.zeros_like(gain))
                        losses.append(F.smooth_l1_loss(a[pos],oracle,beta=.15))
                    neg=(q<.10).nonzero().flatten()
                    if len(neg):
                        hard=neg[logit[neg].topk(min(4,len(neg))).indices]
                        losses.append(.3*a[hard].square().mean())
                else:
                    if len(truth):
                        best,idx=overlaps.max(0)
                        positives[c].append(logit[idx[best>=.5].unique()])
                    negatives[c].append(logit[q<.30])
        for p,n in zip(positives,negatives):
            if not n:continue
            n=torch.cat(n)
            p=torch.cat(p) if p else n[:0]
            if len(n):
                n=n.topk(min(len(n),max(4,3*len(p)))).values
                losses.append(.5*F.softplus(n).mean())
            if len(p):
                losses.append(.5*F.softplus(-p).mean())
                if len(n): losses.append(F.softplus(.4+n[None,:]-p[:,None]).mean())
        zero=next(p for p in self.parameters() if p.requires_grad).reshape(-1)[:0].sum()
        return zero+(torch.stack(losses).mean() if losses else 0.)
