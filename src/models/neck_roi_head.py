"""Class-routed GEN1 candidate scoring and horizontal boundary estimation."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou
from models.road_context import RoadContextHead
from models.postfusion_head import projection
from models.foreground_refinement import shift_score,paired_iou


class NeckROIHead(nn.Module):
    uses_views=True
    uses_neck=True

    def __init__(self,number):
        super().__init__()
        self.base=RoadContextHead(57).requires_grad_(False)
        self.verify=projection(256+6,1)
        self.localize=number==60
        if self.localize:
            self.verify.requires_grad_(False)
            self.edges=nn.ModuleList(projection(32+6,3) for _ in range(2))

    def predict(self,det,evidence,shape,with_parent_scores=False):
        with torch.no_grad():
            parent=self.base.predict(det,evidence[:4],shape,car_only_context=True)[0]
        b,s,c=(parent[k] for k in ('boxes','scores','labels'))
        roi=evidence[-1]
        ped=c==1
        votes=evidence[2][ped]
        info=torch.cat((evidence[1][ped],votes[:,[0,2,5]],s[ped,None]),1)
        semantic=F.layer_norm(roi[ped,:256],(256,))
        scores=s.clone()
        scores[ped]=shift_score(s[ped],.70*self.verify(torch.cat((semantic,info),1)).flatten().tanh())
        out=b.clone(); bins=[]; reachable=s[ped]
        if self.localize:
            edge=roi[ped,256:].reshape(-1,2,16,2)
            reachable=.12*(.4+.6*scores[ped].detach())*(.4+.6*votes[:,0])
            width=(b[ped,2]-b[ped,0]).clamp_min(1)
            aligned=torch.cat((info[:,:-1],scores[ped,None].detach()),1)
            for side,head in enumerate(self.edges):
                signal=edge[:,:,:,side].reshape(-1,32)
                logits=head(torch.cat((F.layer_norm(signal,(32,)),aligned),1))
                bins.append(logits)
                p=logits.softmax(1)
                out[ped,side*2]=b[ped,side*2]+(p[:,2]-p[:,0])*reachable*width
        result=(dict(boxes=out,scores=scores,labels=c),b,bins,reachable)
        return (*result,s) if with_parent_scores else result

    def forward(self,det,evidence,shape):
        return self.predict(det,evidence,shape)[0]

    def loss(self,samples,shape):
        terms=[];good=[];bad=[]
        for det,gt,ev in samples:
            out,base,bins,reach=self.predict(det,ev,shape)
            ped=out['labels']==1;b=base[ped]
            if not len(b):continue
            s=out['scores'][ped].clamp(1e-6,1-1e-6).logit()
            truth=gt['boxes'][gt['labels']==1]
            q=b.new_zeros(len(b)); ids=q.new_empty(0,dtype=torch.long)
            if len(truth):
                iou=box_iou(b,truth); q,owner=iou.max(1)
                best,idx=iou.max(0)
                ids=idx[best>=(.40 if self.localize else .50)].unique()
            if self.localize:
                if len(ids):
                    target=truth[owner[ids]]
                    max_px=(b[ids,2]-b[ids,0]).clamp_min(1)*reach[ids]
                    for side,logits in enumerate(bins):
                        axis=2*side
                        step=((target[:,axis]-b[ids,axis])/max_px.clamp_min(.01)).clamp(-1,1)
                        soft=torch.stack(((-step).clamp_min(0),1-step.abs(),step.clamp_min(0)),1)
                        terms.append(-(soft*logits[ids].log_softmax(1)).sum(1).mean())
                    fit=paired_iou(out['boxes'][ped][ids],target)
                    terms.append(.5*((1-fit)+(q[ids]-fit).relu()).mean())
                bg=(q<.1).nonzero().flatten()
                if len(bg):
                    hard=bg[s[bg].topk(min(len(bg),4)).indices]
                    terms.append(-.15*torch.stack([z[hard].log_softmax(1)[:,1].mean() for z in bins]).mean())
            else:
                if len(ids):good.append(s[ids])
                bad.append(s[q<.15])
        if bad:
            neg=torch.cat(bad); pos=torch.cat(good) if good else neg[:0]
            if len(neg):
                neg=neg.topk(min(len(neg),max(4,2*len(pos)))).values
                terms.append(.35*F.softplus(neg).mean())
            if len(pos):terms.append(.35*F.softplus(-pos).mean())
            if len(pos) and len(neg):terms.append(F.softplus(.35+neg[None,:]-pos[:,None]).mean())
        zero=next(p for p in self.parameters() if p.requires_grad).reshape(-1)[:0].sum()
        return zero+(torch.stack(terms).mean() if terms else 0.)
