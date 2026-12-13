from pathlib import Path
import os
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align,clip_boxes_to_image,distance_box_iou
import train_rgb as rgb
from types import SimpleNamespace
from rgb_mask import foreground
from native_branch_fcbr import native_branch_fcbr

class ViewAttention(nn.Module):
    """Aligned original/flip pyramid maps. Start at the pretrained single-view prediction."""
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Conv2d(384,24,1),nn.SiLU(),nn.Conv2d(24,1,1))
        self.gain=nn.Parameter(torch.zeros(5))
    def forward(self,maps):
        out=[]
        for i,x in enumerate(maps):
            a,b=x.chunk(2);b=b.flip(-1);d=b-a
            w=self.score(torch.cat((a,b,d.abs()),1)).sigmoid()
            out.append(a+self.gain[i].tanh()*w*d)
        return out

class RGB0124(nn.Module):
    """Proposal appearance + class-conditioned foreground, quality and bounded center correction."""
    def __init__(self):
        super().__init__()
        self.category=nn.Embedding(80,12)
        self.fg=self.branch(52,1);self.quality=self.branch(52,1);self.center=self.branch(52,2)
    @staticmethod
    def branch(n,k):
        module=nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,k))
        nn.init.zeros_(module[-1].weight);nn.init.zeros_(module[-1].bias)
        return module
    def forward(self,maps,raw,anchors,coder,targets,semantic_map,semantic_class):
        scores=raw['cls_logits'];deltas=raw['bbox_regression']
        logits=scores.clone();reg=deltas.clone();losses=[]
        for i,(l,d,a) in enumerate(zip(scores,deltas,anchors)):
            with torch.no_grad():
                prior,cat=l.max(1)
                idx=prior.topk(min(1536,len(prior))).indices
                orig=coder.decode_single(d[idx].detach(),a[idx])
                box=clip_boxes_to_image(orig,(384,512));wh=(box[:,2:]-box[:,:2]).clamp_min(1)
                roi=roi_align(maps[i:i+1],[box],(6,6),sampling_ratio=2,aligned=True).flatten(1)
                geom=torch.cat((wh.log()/6,(box[:,:2]+box[:,2:])/box.new_tensor([1024,768])),1)
            c=cat[idx];feat=torch.cat((roi,geom,self.category(c)),1)
            fg=self.fg(feat).flatten();q=self.quality(feat).flatten();step=self.center(feat).tanh()
            scaled_box=box.detach()*box.new_tensor([semantic_map.shape[-1]/maps.shape[-1],semantic_map.shape[-2]/maps.shape[-2]]*2)
            pooled=roi_align(semantic_map[i:i+1],[scaled_box],(2,2),sampling_ratio=2,aligned=True).mean((2,3))
            logits[i,idx]=l[idx]+semantic_class(pooled)
            logits[i,idx,c]=logits[i,idx,c]+1.8*(fg/2).tanh()+.48*(q/2).tanh()
            shift=.045*step*wh
            aw=(a[idx,2:]-a[idx,:2]).clamp_min(1)
            reg[i,idx,:2]=d[idx,:2]+shift/aw*shift.new_tensor(coder.weights[:2])
            if targets is not None:
                from torchvision.ops import box_iou
                gt=targets[i]
                quality=fg.new_zeros(len(idx))
                if len(gt['boxes']):
                    ov=box_iou(box,gt['boxes']).masked_fill(c[:,None]!=gt['labels'][None,:],0)
                    quality,owner=ov.max(1)
                    pos=quality>.3
                    if pos.any():
                        truth=gt['boxes'][owner[pos]]
                        offset=((truth[:,:2]+truth[:,2:]-orig[pos,:2]-orig[pos,2:])/(2*wh[pos])).clamp(-.045,.045)
                        losses.append(F.smooth_l1_loss(.045*step[pos],offset,beta=.02))
                pos=quality>=.5;neg=quality<.2
                term=F.binary_cross_entropy_with_logits(fg,pos.float(),reduction='none')
                if pos.any():losses.append(term[pos].mean())
                if neg.any():losses.append(term[neg].mean())
                losses.append(F.binary_cross_entropy_with_logits(q,quality))
        return dict(cls_logits=logits,bbox_regression=reg),torch.stack(losses).mean() if losses else None

class Full(nn.Module):
    def __init__(self):
        super().__init__();self.core=rgb.build(True)
        rgb.set_refinements(self.core,['object_context'])
        self.semantic_class = nn.Linear(128,80)
        nn.init.zeros_(self.semantic_class.weight)
        nn.init.zeros_(self.semantic_class.bias)
        self.views=ViewAttention();self.refine=RGB0124();self.features={}
        for kind,branch in [('cls',self.core.head.classification_head),('reg',self.core.head.regression_head)]:
            for i,block in enumerate(branch.module_list):block[0].register_forward_hook(rgb.capture(self.features,kind+'_'+str(i)))
    def forward(self,images,targets=None,progress=1.):
        m=self.core;x=rgb.encode(images);luma=x[:,-1,3:4]
        paired=torch.cat((x,x.flip(-1)),0)
        if targets is not None:
            roi=foreground(targets,x)
            edge=(luma-F.avg_pool2d(luma,5,1,2,count_include_pad=False)).abs()
            m.neck.detail.image_edge=torch.cat((edge,edge.flip(-1)),0)
            mask=F.adaptive_avg_pool2d(roi,(32,42))
            m.neck.detail.foreground=torch.cat((mask,mask.flip(-1)),0)
        maps=self.views(m.neck(m.backbone(paired.transpose(0,1).contiguous())))
        raw=m.head(maps);anchors=m.anchor_generator(maps,m.args.image_shape)
        pred,aux=self.refine(luma,raw,anchors,m.box_coder,targets,maps[0],self.semantic_class)
        if targets is None:return maps,pred
        matches=[m.proposal_matcher(distance_box_iou(t['boxes'],a)) if len(t['boxes']) else torch.full((len(a),),-1,device=a.device,dtype=torch.long) for a,t in zip(anchors,targets)]
        detection=sum(m.compute_loss(targets,pred,anchors,matches).values())
        weights=[1+F.adaptive_avg_pool2d(roi,f.shape[-2:]) for f in maps]
        branch={k:v*weights[int(k.split('_')[-1])] for k,v in self.features.items()}
        freq,_=native_branch_fcbr(SimpleNamespace(reference=[f*w for f,w in zip(maps,weights)],features=branch))
        self.features.clear()
        kcl=m.neck.detail.kcl;m.neck.detail.kcl=None
        return detection+.08*aux+progress*(.005*freq+.02*kcl),dict(fcbr=freq,kcl=kcl,head=aux)
