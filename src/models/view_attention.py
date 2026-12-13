import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou, batched_nms


def views(x,short):
    _,_,h,w=x.shape
    ch,cw=round(h*.82),round(w*.70)
    # Choose the vertical band with most event edges, using only this sample.
    energy=short[-2:].float().sum((0,1))
    vertical=(energy[1:]-energy[:-1]).abs().sum(1)
    y=int(vertical.unfold(0,ch-1,1).sum(1).argmax())
    result=[(x,(0,0,w,h,False)),(short,(0,0,w,h,False)),(x.flip(-1),(0,0,w,h,True)),(short.flip(-1),(0,0,w,h,True))]
    for left in (0,w-cw):
        crop=short[...,y:y+ch,left:left+cw]
        zoom=F.interpolate(crop,size=(h,w),mode='nearest')
        result.append((zoom,(left,y,cw,ch,False)))
    return result


def focus_views(short,initial,shape):
    # Rank spatial windows by uncertain small proposals and recent edge activity.
    h,w=shape
    ch,cw=round(h*.64),round(w*.54)
    boxes,scores,labels=initial['boxes'],initial['scores'],initial['labels']
    device=short.device
    boxes,scores=boxes.to(device),scores.to(device)
    valid=boxes.isfinite().all(1) & scores.isfinite();boxes,scores=boxes[valid],scores[valid]
    centers=(boxes[:,:2]+boxes[:,2:])*.5
    area=(boxes[:,2:]-boxes[:,:2]).clamp_min(0).prod(-1)
    demand=(scores.clamp_min(0).sqrt()*(1-scores).clamp_min(.1)
            /(1+area/(.025*h*w)))
    energy=short[-2:].float().abs().sum((0,1))
    edges=(energy-F.avg_pool2d(energy[None,None],5,1,2,count_include_pad=False)[0,0]).abs()
    ys=torch.linspace(0,h-ch,4,device=device).round().long()
    xs=torch.linspace(0,w-cw,6,device=device).round().long()
    y,x=torch.meshgrid(ys,xs,indexing='ij')
    x,y=x.flatten(),y.flatten()
    inside=((centers[:,0,None]>=x+.05*cw)&(centers[:,0,None]<x+.95*cw)
            &(centers[:,1,None]>=y+.05*ch)&(centers[:,1,None]<y+.95*ch))
    mass=(inside*demand[:,None]).sum(0)
    integral=F.pad(edges.cumsum(0).cumsum(1),(1,0,1,0))
    salience=integral[y+ch,x+cw]-integral[y,x+cw]-integral[y+ch,x]+integral[y,x]
    priority=mass/mass.amax().clamp_min(1e-5)+.35*salience/salience.amax().clamp_min(1.)
    first=priority.argmax()
    overlap=((cw-(x-x[first]).abs()).clamp_min(0)*(ch-(y-y[first]).abs()).clamp_min(0))/(ch*cw)
    second=priority.masked_fill(overlap>.45,-torch.inf).argmax()
    result=[]
    for k in (first,second):
        top,left=int(y[k]),int(x[k])
        view=F.interpolate(short[...,top:top+ch,left:left+cw],size=(h,w),mode='nearest')
        result.append((view,(left,top,cw,ch,False)))
    return result

def remap(d,window,shape):
    h,w=shape;left,top,cw,ch,flip=window;b=d['boxes'].clone().float()
    valid=torch.isfinite(b).all(1) & (b[:,2:]>b[:,:2]).all(1) & torch.isfinite(d["scores"])
    b=b[valid]; d={k:v[valid] for k,v in d.items()}
    if flip:b[:,[0,2]]=w-b[:,[2,0]]
    quality=torch.ones(len(b),device=b.device)
    if cw<w:
        # A box truncated by an internal crop boundary is poor localization evidence.
        for coord,internal,margin in [(b[:,0],left>0,3),(w-b[:,2],left+cw<w,3),
                                      (b[:,1],top>0,3),(h-b[:,3],top+ch<h,3)]:
            if internal:quality=quality*torch.where(coord<margin,.35,1.)
    b=b*b.new_tensor([cw/w,ch/h,cw/w,ch/h])+b.new_tensor([left,top,left,top])
    return b,d['scores'].float(),d['labels'],quality,b.new_tensor([[left,top,left+cw,top+ch]])


class ViewAttention(nn.Module):
    def __init__(self):
        super().__init__()
        import json
        from pathlib import Path
        self.config=json.loads(Path(__file__).with_name('fusion_config.json').read_text())
        relation_loss.use_rank=self.config.get('rank_context',False)
        self.event_quality=nn.Sequential(nn.Linear(11,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.event_quality[-1].weight);nn.init.zeros_(self.event_quality[-1].bias)
        self.rank_context=nn.Sequential(nn.Linear(23,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.rank_context[-1].weight);nn.init.zeros_(self.rank_context[-1].bias)
        self.geometry=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,4))
        nn.init.zeros_(self.geometry[-1].weight);nn.init.zeros_(self.geometry[-1].bias)
        self.loc_prior=nn.Embedding(2,8)
        self.agreement=nn.Linear(3,1,bias=False)
        nn.init.zeros_(self.loc_prior.weight)
        nn.init.zeros_(self.agreement.weight)
        self.view_prior=nn.Embedding(2,8)
        self.support_gain=nn.Embedding(2,2)
        nn.init.zeros_(self.view_prior.weight);nn.init.zeros_(self.support_gain.weight)
        self.relevance=nn.Sequential(nn.Linear(7,16),nn.SiLU(),nn.Linear(16,1))
        self.score=nn.Sequential(nn.Linear(5,16),nn.SiLU(),nn.Linear(16,1))
        for layer in (self.relevance[-1],self.score[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,proposals):
        evidence=None
        if self.config.get('event_quality',False):
            evidence=torch.cat([p[5] for p in proposals])
            proposals=[p[:5] for p in proposals]
        boxes,scores,labels,quality,windows=map(torch.cat,zip(*proposals))
        if not len(boxes):return {'boxes':boxes,'scores':scores,'labels':labels}
        ids=torch.cat([torch.full_like(p[2],i) for i,p in enumerate(proposals)])
        ov=box_iou(boxes,boxes)
        # At most one vote per view; duplicated SSD anchors must not dominate.
        choices=[];valid=[]
        for v in range(len(proposals)):
            allowed=(ids[None,:]==v)&(labels[:,None]==labels[None,:])
            best,idx=ov.masked_fill(~allowed,-1).max(1)
            own=ids==v
            choices.append(torch.where(own,torch.arange(len(boxes),device=ids.device),idx))
            valid.append((best>=self.config['iou'])|own)
        idx=torch.stack(choices,1);mask=torch.stack(valid,1)
        neigh=boxes[idx];s=scores[idx];qual=quality[idx]
        iou=ov.gather(1,idx)
        size=(boxes[:,2:]-boxes[:,:2]).clamp_min(1)
        rel=(neigh-boxes[:,None])/size.repeat(1,2)[:,None]
        pair=torch.cat((rel,iou[...,None],s[...,None],qual[...,None]),-1)
        weights=(2*iou+(s*qual).clamp_min(1e-5).log()+.25*self.relevance(pair).squeeze(-1).tanh()).masked_fill(~mask,-1e4).softmax(1)
        if self.config['class_views']:
            # Modulate each view's contribution by class and box size.
            scale=(size.prod(1).sqrt()/48.).log().clamp(-2,2)
            prior=self.view_prior(labels.long()).tanh()
            weight_logits=(weights.clamp_min(1e-8).log()+prior*(1+.25*scale[:,None]))
            weights=weight_logits.masked_fill(~mask,-1e4).softmax(1)
        fused=(weights[...,None]*neigh).sum(1)
        if self.config.get('loc_split',False):
            # Location reliability can differ from the confidence of a cropped view.
            loc=(weights.clamp_min(1e-8).log()+self.loc_prior(labels.long()).tanh()
                 +self.agreement(torch.stack((iou,qual,rel.abs().mean(-1)),dim=-1)).squeeze(-1).tanh())
            loc=loc.masked_fill(~mask,-1e4).softmax(1)
            fused=(loc[...,None]*neigh).sum(1)
        confidence=(weights*s*qual).sum(1).clamp(1e-5,1-1e-5)
        area=((boxes[:,2:]-boxes[:,:2]).clamp_min(0)).prod(1).clamp_min(.01)
        overlap=(torch.minimum(boxes[:,None,2:],windows[None,:,2:])-torch.maximum(boxes[:,None,:2],windows[None,:,:2])).clamp_min(0).prod(-1)
        eligible=(overlap/area[:,None]>.75)|mask
        support=mask.float().sum(1)/eligible.sum(1).clamp_min(1)
        feat=torch.stack((confidence,support,scores,quality,labels.float()),1)
        gain=self.config['support']
        if self.config['class_views']:
            factors=self.support_gain(labels.long()).tanh()
            gain=gain+factors[:,0]+.5*factors[:,1]*scale
        final=(confidence.logit()+gain*(support-.5)+.2*self.score(feat).flatten().tanh()).sigmoid()
        if self.config.get('geometry',False):
            # A weighted average cannot extend beyond visible contours. Learn extent
            # corrections from variation among views, box size, class and support.
            spread=(weights[:,:,None]*rel.square()).sum(1).clamp_min(1e-8).sqrt()
            geom=torch.cat((spread,size.log()/5,confidence[:,None],support[:,None],
                            labels[:,None].float(),(weights*iou).sum(1)[:,None]),1)
            delta=self.geometry(geom).tanh()
            wh=(fused[:,2:]-fused[:,:2]).clamp_min(1.)
            center=(fused[:,2:]+fused[:,:2])*.5+.13*delta[:,:2]*wh
            wh=wh*(.23*delta[:,2:]).exp()
            fused=torch.cat((center-wh*.5,center+wh*.5),1)
            bounds=windows.amax(0)[2:].repeat(2)
            fused=fused.clamp_min(0).minimum(bounds)
        if evidence is not None:
            context=torch.cat((evidence,confidence[:,None],support[:,None],quality[:,None]),1)
            event_delta=self.event_quality(context).gather(1,labels[:,None]).flatten().tanh()
            final=(final.clamp(1e-5,1-1e-5).logit()+event_delta).sigmoid()
        if self.config.get('protect',False):
            # Preserve pedestrian detections from a designated full-field exposure.
            reference=int(self.config.get('reference_view',0))
            original=(ids==reference)&(labels==1)
            secondary=torch.zeros_like(original)
            second=self.config.get('second',-1)
            if second>=0:
                secondary=(ids==second)&(labels==1)
                if original.any():
                    overlap_ref=ov[:,original].amax(1)
                    secondary=secondary&(overlap_ref<self.config.get('unique_iou',.55))
                original=original|secondary
            if original.any():
                affinity=ov[:,original].amax(1)
            else:affinity=torch.zeros_like(final)
            new=(labels==1)&~original&(affinity<.45)&(mask.sum(1)>=2)
            car=labels==0
            keep=car|original|new
            blend=self.config.get('blend',.15)
            final=torch.where(original,(1.-blend)*scores+blend*final,final)
            if evidence is not None:
                final=torch.where(original,(final.clamp(1e-5,1-1e-5).logit()+.8*event_delta).sigmoid(),final)
            final=torch.where(secondary,self.config.get('secondary_score',1.)*final,final)
            final=torch.where(new,final*self.config.get('novel',.65),final)
            if self.config.get('rank_context',False):
                # The same detection can be consistent at one duration but missing
                # at another. Use the visibility mask when comparing confidences.
                context=torch.cat((s*qual*mask,mask.float(),size.log()/5,
                                   support[:,None],confidence[:,None],scores[:,None],
                                   (weights*iou).sum(1)[:,None],quality[:,None]),1)
                correction=self.rank_context(context).gather(1,labels[:,None]).flatten()
                final=(final.clamp(1e-5,1-1e-5).logit()+1.5*correction.tanh()).sigmoid()
            fused=torch.where(original[:,None],(1.-blend)*boxes+blend*fused,fused)
            fused,final,labels=fused[keep],final[keep],labels[keep]
        return {'boxes':fused,'scores':final,'labels':labels}

    @staticmethod
    def post(out):
        keep=batched_nms(out['boxes'],out['scores'],out['labels'],.50)[:100]
        return {k:v[keep] for k,v in out.items() if k!="proposal_views"}

def relation_loss(out,target):
    from torchvision.ops import generalized_box_iou_loss
    b,s,l=out['boxes'],out['scores'],out['labels']
    if not len(b):return s.sum()*0.
    if len(target['boxes']):
        quality,idx=box_iou(b.detach(),target['boxes']).masked_fill(l[:,None]!=target['labels'][None],0).max(1)
    else:quality=torch.zeros_like(s)
    pos=quality>=.45
    soft=(quality>=.5).to(s.dtype)
    with torch.autocast(device_type=s.device.type,enabled=False):
        error=F.binary_cross_entropy(s.float().clamp(1e-6,1-1e-6),soft,reduction='none')
    neg=error[~pos];hard=neg.topk(min(len(neg),max(8,3*int(pos.sum())))).values
    loss=torch.cat((error[pos],hard)).mean()
    if getattr(out.get('scores'),'requires_grad',False) and getattr(relation_loss,'use_rank',False):
        terms=[]
        for category in (0,1):
            positives=s[(l==category)&(quality>=.5)]
            negatives=s[(l==category)&(quality<.3)]
            if len(positives) and len(negatives):
                high=negatives.topk(min(16,len(negatives))).values
                terms.append(F.softplus(.5+high.clamp(1e-5,1-1e-5).logit()[None,:]
                             -positives.clamp(1e-5,1-1e-5).logit()[:,None]).mean())
        if terms:loss=loss+.2*torch.stack(terms).mean()

    if pos.any():loss=loss+generalized_box_iou_loss(b[pos],target['boxes'][idx[pos]],reduction='mean')
    return loss
