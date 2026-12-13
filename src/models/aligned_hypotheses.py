"""Task-specific coordinate selection and rank supervision from two event windows."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou
from models.complementary_head import ComplementaryHead
from models.foreground_refinement import paired_iou,shift_score
from models.postfusion_head import projection
from models.SSD_utils import filter_boxes


def match_windows(base, windows):
    b=base['boxes'];score=base['scores'];label=base['labels']; n=len(b)
    span=(b[:,2:]-b[:,:2]).clamp_min(1).repeat(1,2)
    candidates=[]; features=[]; valid=[]
    for window,(wb,ws,wc) in enumerate(windows):
        raw=filter_boxes(dict(boxes=wb,scores=ws,labels=wc))
        rb,rs,rc=(raw[k] for k in ('boxes','scores','labels'))
        if len(rb):
            ov=box_iou(b,rb)
            allowed=(label[:,None]==rc[None,:])&(ov>=.45)
            # Keep both a close match and a potentially better-scoring offset alternative.
            utility=ov+.18*rs[None,:]
            idx=utility.masked_fill(~allowed,-1).topk(min(2,len(rb)),1).indices
            if idx.shape[1]==1: idx=idx.expand(-1,2)
            for k in range(2):
                ix=idx[:,k]; same=allowed.gather(1,ix[:,None]).flatten()
                if k==1:same=same&(ix!=idx[:,0])
                delta=((rb[ix]-b)/span).clamp(-.28,.28)
                dy=(delta[:,1]+delta[:,3])*.5
                # Preserve the car height recovered in the precision ablation.
                delta=torch.stack((delta[:,0],torch.where(label==0,dy,delta[:,1]),
                                   delta[:,2],torch.where(label==0,dy,delta[:,3])),1)
                candidate=b+span*delta
                wh=b[:,2:]-b[:,:2]
                ratio=(candidate[:,2:]-candidate[:,:2]).clamp_min(1)/wh.clamp_min(1)
                v=torch.cat((delta,ratio.log(),score[:,None],rs[ix,None],
                             ov.gather(1,ix[:,None]),wh.clamp_min(1).log()/5.,
                             torch.full_like(score[:,None],float(window))),1)
                features.append(torch.where(same[:,None],v,torch.zeros_like(v)))
                candidates.append(torch.where(same[:,None],candidate,b));valid.append(same)
        else:
            for k in range(2):
                features.append(b.new_zeros(n,12));candidates.append(b);valid.append(label!=label)
    return torch.stack(candidates,1),torch.stack(features,1),torch.stack(valid,1)


class AlignedHypotheses(nn.Module):
    uses_views=True
    uses_neck=True
    uses_recovery=True

    def __init__(self,n):
        super().__init__()
        self.parent=ComplementaryHead(62).requires_grad_(False)
        self.quality=nn.ModuleList(projection(12,1) for _ in range(2))
        self.ranking=n==64
        if self.ranking:
            self.quality.requires_grad_(False)
            self.ranker=nn.ModuleList(projection(10,1) for _ in range(2))

    def predict(self,det,evidence,shape,route_by_class=False):
        with torch.no_grad():
            base=self.parent(det,evidence,shape)
            original=filter_boxes(self.parent.retained(det,evidence,shape)[0])
            b,s,c=(base[k] for k in ('boxes','scores','labels'))
            candidates,features,valid=match_windows(base,evidence[-1])
            # Require two-window corroboration for supplemental pedestrian detections only.
            trusted=(c==0)|valid[:,0]&valid[:,2]
            old=original['boxes'][original['labels']==1]
            if len(old): trusted=trusted|((c==1)&(box_iou(b,old).amax(1)>.9999))
            b,s,c,candidates,features,valid=(x[trusted] for x in (b,s,c,candidates,features,valid))
        merit=s.new_zeros(valid.shape)
        for cat,head in enumerate(self.quality):
            pick=c==cat
            merit[pick]=head(features[pick]).squeeze(-1).tanh()
        best,index=merit.masked_fill(~valid,-2).max(1)
        selected=candidates[torch.arange(len(c),device=c.device),index]
        # A positive margin is required to displace an established detection.
        boxes=torch.where((best>.12)[:,None],selected,b)
        scores=s.clone()
        if self.ranking:
            count=valid.sum(1).clamp_min(1)
            summary=torch.stack((s,valid.float().mean(1),features[:,:,7].amax(1),
                    features[:,:,8].amax(1),features[:,:,7].sum(1)/count,
                    features[:,:,8].sum(1)/count,best.clamp(-1,1),
                    (merit*valid).sum(1)/count,(best>.12).float(),
                    ((boxes-b).abs()/(b[:,2:]-b[:,:2]).clamp_min(1).repeat(1,2)).mean(1)),1)
            for cat,head in enumerate(self.ranker):
                pick=c==cat
                scores[pick]=shift_score(s[pick],.45*head(summary[pick]).flatten().tanh())
        if route_by_class:
            boxes=torch.where((c==0)[:,None],b,boxes)
            scores=torch.where(c==0,s,scores)
        return dict(boxes=boxes,scores=scores,labels=c),b,candidates,merit,valid

    def forward(self,det,evidence,shape):
        return self.predict(det,evidence,shape)[0]

    def loss(self,samples,shape):
        errors=[]; buckets=[[],[]]
        for det,gt,ev in samples:
            out,b,alt,merit,valid=self.predict(det,ev,shape)
            for cat in (0,1):
                sel=out['labels']==cat
                if not sel.any():continue
                truth=gt['boxes'][gt['labels']==cat]
                score=out['scores'][sel]; boxes=out['boxes'][sel]
                if self.ranking:
                    # A ground truth contributes at most one positive per IoU threshold.
                    labels=score.new_zeros(len(score),3)
                    if len(truth):
                        iou=box_iou(boxes.detach(),truth);q,idx=iou.max(0)
                        for t,cut in enumerate((.50,.65,.75)):
                            labels[idx[q>=cut].unique(),t]=1.
                    buckets[cat].append((score.clamp(1e-5,1-1e-5).logit(),labels))
                else:
                    v=valid[sel];pred=merit[sel]
                    if not v.any():continue
                    q=b.new_zeros(int(sel.sum()))
                    if len(truth):
                        q,owner=box_iou(b[sel],truth).max(1)
                        rows,cols=(v&(q[:,None]>=.30)).nonzero(as_tuple=True)
                        if len(rows):
                            actual=paired_iou(alt[sel][rows,cols],truth[owner[rows]])
                            target=((actual-q[rows])/.12).clamp(-1,1)
                            for group in (target<-.10,target.abs()<=.10,target>.10):
                                if group.any():
                                    errors.append(F.smooth_l1_loss(pred[rows[group],cols[group]],target[group],beta=.15))
                    bg=v&(q[:,None]<.1)
                    if bg.any():errors.append(.20*(pred[bg]+.25).square().mean())
        for bucket in buckets:
            if not bucket:continue
            logits,labels=map(torch.cat,zip(*bucket))
            ranks=logits.detach().argsort(descending=True).argsort().float()+1
            for t,scale in enumerate((1.,.6,.4)):
                pos=labels[:,t].bool();neg=~pos
                if not pos.any() or not neg.any():continue
                nid=neg.nonzero().flatten()
                nid=nid[logits[nid].detach().topk(min(32,len(nid))).indices]
                dist=(ranks[pos,None].reciprocal()-ranks[nid][None,:].reciprocal()).abs()
                errors.append(scale*(dist*F.softplus(.2+logits[nid][None,:]-logits[pos,None])).sum()/dist.sum().clamp_min(1e-6))
        zero=next(p for p in self.parameters() if p.requires_grad).reshape(-1)[:0].sum()
        return zero+(torch.stack(errors).mean() if errors else 0.)
