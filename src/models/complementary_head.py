"""Separate score and boundary transfer, with an optional two-window recovery head."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou,batched_nms
from models.SSD_utils import filter_boxes
from models.neck_roi_head import NeckROIHead
from models.postfusion_head import projection
from models.foreground_refinement import paired_iou,shift_score


class ComplementaryHead(nn.Module):
    uses_neck=True
    uses_views=True

    def __init__(self,number):
        super().__init__()
        self.parent=NeckROIHead(60).requires_grad_(False)
        self.edge_weight=projection(11,2)
        self.uses_recovery=number==62
        if self.uses_recovery:
            self.edge_weight.requires_grad_(False)
            self.admit=nn.ModuleList(projection(11,1) for _ in range(2))
            self.vote=nn.ModuleList(projection(11,1) for _ in range(2))

    def retained(self,det,ev,shape):
        with torch.no_grad():
            out,old,bins,_,parent_scores=self.parent.predict(det,ev[:5],shape,with_parent_scores=True)
        ped=out['labels']==1
        left,right=(x.softmax(1) for x in bins)
        features=torch.cat((left,right,ev[2][ped][:,[0,2,5]],ev[1][ped]),1)
        correction=(out['boxes'][ped]-old[ped])[:,[0,2]]
        # The pretrained edge estimate is the starting point; scores come from the routed head.
        factor=1.+.75*self.edge_weight(features).tanh()
        boxes=out['boxes'].clone()
        residual=(factor-1.)*correction
        boxes[ped,0]+=residual[:,0]
        boxes[ped,2]+=residual[:,1]
        return dict(boxes=boxes,labels=out['labels'],scores=parent_scores),old,correction,factor

    def recovery(self,base,views,shape):
        # Both windows are in the original image coordinates.
        merged=[filter_boxes(dict(boxes=b,scores=s,labels=c)) for b,s,c in views]
        b,s,c=(torch.cat([v[k] for v in merged]) for k in ('boxes','scores','labels'))
        window=torch.cat([torch.full_like(v['labels'],i) for i,v in enumerate(merged)])
        if len(b):
            near=box_iou(b,base['boxes']).masked_fill(c[:,None]!=base['labels'][None,:],0).amax(1) if len(base['boxes']) else torch.zeros_like(s)
            keep=(near<.45)&(s>.005)
            b,s,c,near,window=b[keep],s[keep],c[keep],near[keep],window[keep]
        if not len(b):
            empty=dict(boxes=b,scores=s,labels=c)
            return empty,s,b
        agreement=box_iou(b,b).masked_fill((window[:,None]==window[None,:])|(c[:,None]!=c[None,:]),0)
        ov,other=agreement.max(1)
        wh=(b[:,2:]-b[:,:2]).clamp_min(1)
        delta=(b[other]-b)/wh.repeat(1,2)
        supported=ov>=.4
        direction=torch.where(supported[:,None],delta.clamp(-.15,.15),torch.zeros_like(delta))
        pos=b[:,3]/shape[0]
        x=torch.cat((s[:,None],near[:,None],ov[:,None],(s[other]*supported)[:,None],window[:,None].float(),
                     wh.log()/5.,pos[:,None],direction.abs().mean(1,keepdim=True),
                     (wh[:,0]/wh[:,1]).log().clamp(-3,3)[:,None],supported.float()[:,None]),1)
        admission=s.clone(); geom=s.clone()
        for cat in (0,1):
            pick=c==cat
            admission[pick]=self.admit[cat](x[pick]).flatten()
            geom[pick]=self.vote[cat](x[pick]).flatten()
        confidence=shift_score(s,2*admission.tanh())
        boxes=b+.4*confidence.detach()[:,None]*geom.tanh()[:,None]*direction*wh.repeat(1,2)
        return dict(boxes=boxes,labels=c,scores=confidence),admission,b

    def forward(self,det,evidence,shape):
        base=self.retained(det,evidence,shape)[0]
        if not self.uses_recovery:return base
        # Apply the existing eligibility rule before reserving any of the detector's 100 slots.
        base=filter_boxes(base)
        aux=filter_boxes(self.recovery(base,evidence[-1],shape)[0])
        keep=batched_nms(aux['boxes'],aux['scores'],aux['labels'],.45)[:10]
        keep=keep[aux['scores'][keep]>=.05]
        combined={k:torch.cat((v,aux[k][keep])) for k,v in base.items()}
        if len(combined['scores'])>100:
            order=combined['scores'].argsort(descending=True)[:100]
            combined={k:v[order] for k,v in combined.items()}
        return combined

    def loss(self,samples,shape):
        terms=[]
        for det,gt,ev in samples:
            base,old,delta,factor=self.retained(det,ev,shape)
            if not self.uses_recovery:
                mask=base['labels']==1;b=base['boxes'][mask]
                truth=gt['boxes'][gt['labels']==1]
                if not len(truth) or not len(b):continue
                iou=box_iou(old[mask],truth)
                best,idx=iou.max(0)
                ok=best>=.40
                if ok.any():
                    fitted=b[idx[ok]]; target=truth[ok]
                    width=(target[:,2]-target[:,0]).clamp_min(1)
                    err=(fitted[:,[0,2]]-target[:,[0,2]])/width[:,None]
                    terms.append(F.smooth_l1_loss(err,torch.zeros_like(err),beta=.04)+
                                 .4*(1-paired_iou(fitted,target)).mean()+.02*(factor[idx[ok]]-1).square().mean())
                continue
            base=filter_boxes(base)
            aux,_,before=self.recovery(base,ev[-1],shape)
            for c in (0,1):
                sel=aux['labels']==c; boxes=aux['boxes'][sel]
                if not len(boxes):continue
                truth=gt['boxes'][gt['labels']==c];logits=aux['scores'][sel].clamp(1e-5,1-1e-5).logit()
                q=torch.zeros_like(logits); utility=torch.zeros_like(logits)
                if len(truth):
                    q,owner=box_iou(before[sel],truth).max(1)
                    held=base['boxes'][base['labels']==c]
                    prev=box_iou(truth,held).amax(1) if len(held) else q.new_zeros(len(truth))
                    utility=(q>=.5)&((prev[owner]<.5)|(q>prev[owner]+.05))
                    fit=q>=.35
                    if fit.any():terms.append(.25*(1-paired_iou(boxes[fit],truth[owner[fit]])).mean())
                useful=utility.bool()
                if useful.any():terms.append(F.softplus(-logits[useful]).mean())
                neg=(q<.30)|((q>=.50)&~useful)
                if neg.any():
                    hard=logits[neg].topk(min(int(neg.sum()),max(4,2*int(useful.sum())))).values
                    terms.append(.5*F.softplus(hard).mean())
        zero=next(p for p in self.parameters() if p.requires_grad).reshape(-1)[:0].sum()
        return zero+(torch.stack(terms).mean() if terms else 0.)
