"""Class-specific appearance calibration with detached multisource boundary evidence."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou

from models.aligned_hypotheses import AlignedHypotheses
from models.foreground_refinement import paired_iou,shift_score
from models.postfusion_head import projection


class ClasswiseFive(nn.Module):
    uses_views=True
    uses_neck=True
    uses_recovery=True

    def __init__(self,number):
        super().__init__()
        self.number=number
        self.base=AlignedHypotheses(64).requires_grad_(False)
        self.appearance=nn.ModuleList(projection(13,1) for _ in range(2))
        self.boundary=projection(16,2)
        self.coupling=projection(12,1)
        self.router=nn.ModuleList(projection(13,2) for _ in range(2))
        self.requires_grad_(False)
        trainable={65:self.appearance[0],66:self.appearance[1],67:self.boundary,
                   68:self.coupling,69:self.router}[number]
        trainable.requires_grad_(True)
        self.register_buffer('library',torch.zeros(2,2,192,256))
        self.register_buffer('groups',torch.full((2,2,192),-1,dtype=torch.long))

    @torch.no_grad()
    def encode(self,det,ev,shape):
        out,_,alts,merit,valid=self.base.predict(det,ev,shape,route_by_class=True)
        b,s,c=(out[k] for k in ('boxes','scores','labels'))
        n=len(s)
        if len(det['boxes']):
            iou=box_iou(b,det['boxes']).masked_fill(c[:,None]!=det['labels'][None,:],0)
            overlap,index=iou.max(1)
            raw=ev[4][index,:256].reshape(n,2,128)
            desc=F.normalize(raw-raw.mean(2,keepdim=True),dim=2).flatten(1)*(.5**.5)
            votes=ev[2][index][:,[0,2,5,7]]
            event=ev[0][index,0]
            bands=torch.stack((event[:,0,:].mean(1),event[:,1,:].mean(1),event[:,3,:].mean(1),event[:,4,:].mean(1)),1)
            bands=bands/(1+bands.mean(1,keepdim=True))
        else:
            overlap=s.new_zeros(n);desc=s.new_zeros(n,256)
            votes=s.new_zeros(n,4);bands=s.new_zeros(n,4)
        wh=(b[:,2:]-b[:,:2]).clamp_min(1.)
        # Bound each vertical edge by the observed vertical offsets across views.
        dy=((alts[:,:,[1,3]]-b[:,None,[1,3]])/wh[:,None,1:2]).clamp(-.16,.16)
        dy=torch.where(valid[:,:,None],dy,torch.zeros_like(dy))
        low=dy.amin(1).clamp_max(0); high=dy.amax(1).clamp_min(0)
        geo=torch.cat((low,high,bands,votes,wh.log()/5,s[:,None],overlap[:,None]),1)
        return out,desc,geo

    @torch.no_grad()
    def build_library(self,training):
        examples=[[[] for _ in range(2)] for _ in range(2)]
        for gt,(out,desc,geo),group in training:
            for cat in (0,1):
                idx=((out['labels']==cat)&(geo[:,-1]>.55)).nonzero().flatten()
                if not len(idx):continue
                b=out['boxes'][idx];truth=gt['boxes'][gt['labels']==cat]
                q=b.new_zeros(len(b));pos=idx[:0]
                if len(truth):
                    iou=box_iou(b,truth);q=iou.amax(1);best,who=iou.max(0)
                    pos=idx[who[best>=.50].unique()]
                neg=idx[q<.10]
                if len(neg):neg=neg[out['scores'][neg].topk(min(len(neg),4)).indices]
                for fg,ids in enumerate((neg,pos)):
                    examples[cat][fg].extend((desc[i],group) for i in ids)
        rng=torch.Generator().manual_seed(867)
        for cat in (0,1):
            for fg in (0,1):
                pool=examples[cat][fg]
                for k,i in enumerate(torch.randperm(len(pool),generator=rng)[:192].tolist()):
                    x,g=pool[i];self.library[cat,fg,k].copy_(x);self.groups[cat,fg,k]=g

    def affinities(self,d,cat,group):
        parts=[]
        for fg in (0,1):
            groups=self.groups[cat,fg]
            keep=(groups>=0)&(groups!=group)
            bank=self.library[cat,fg,keep]
            if len(bank):
                sim=d@bank.T
                v=sim.topk(min(5,len(bank)),dim=1).values
                parts.extend((v[:,0],v.mean(1)))
            else:
                parts.extend((d.new_zeros(len(d)),d.new_zeros(len(d))))
        return torch.stack(parts,1)

    def read(self,cached,group=-2):
        out,desc,g=cached;b,s,c=(out[k] for k in ('boxes','scores','labels'))
        low,high=g[:,:2],g[:,2:4]
        original=b.clone(); boxes=b.clone();scores=s.clone()
        for cat in (0,1):
            m=c==cat
            aff=self.affinities(desc[m],cat,group)
            feat=torch.cat((aff,aff[:,2:]-aff[:,:2],g[m,8:11],g[m,12:]),1)
            app=.75*self.appearance[cat](feat).flatten().tanh()*(g[m,-1]>.55)
            use_app=self.number==(65+cat) or (cat==1 and self.number>=68) or self.number==69
            score_shift=app if use_app else torch.zeros_like(app)
            use_box=cat==1 and self.number>=67
            offset=b.new_zeros((int(m.sum()),2))
            if use_box:
                raw=self.boundary(g[m]).tanh()
                # Both signs have a usable derivative at zero.
                offset=raw*torch.where(raw>=0,high[m],-low[m])
                offset=offset*(.35+.65*s[m,None])
            if self.number>=68 and cat==1:
                alignment=torch.cat((aff,g[m,8:12],offset,app[:,None],s[m,None]),1)
                score_shift=score_shift+.5*self.coupling(alignment).flatten().tanh()
            if self.number==69:
                # Initialize as a half mixture to permit learning in either direction.
                mix=self.router[cat](feat).sigmoid()
                score_shift=score_shift*mix[:,0]
                offset=offset*mix[:,1:2]
            scores[m]=shift_score(s[m],score_shift)
            if use_box:
                height=(b[m,3]-b[m,1]).clamp_min(1.)
                boxes[m,1]=b[m,1]+height*offset[:,0]
                boxes[m,3]=b[m,3]+height*offset[:,1]
        return dict(boxes=boxes,scores=scores,labels=c)

    def forward(self,det,evidence,shape):
        return self.read(self.encode(det,evidence,shape))

    def cached_loss(self,batch):
        terms=[];bins=[[[],[]],[[],[]]]
        for gt,cache,group in batch:
            base=cache[0]
            o=self.read(cache,group)
            for cat in (0,1):
                if self.number!=69 and cat!=(0 if self.number==65 else 1):continue
                m=o['labels']==cat;b=o['boxes'][m]
                if not len(b):continue
                tr=gt['boxes'][gt['labels']==cat]
                q=b.new_zeros(len(b));ids=q.new_empty(0,dtype=torch.long)
                if len(tr):
                    i=box_iou(b.detach(),tr);q,owner=i.max(1);best,idx=i.max(0)
                    ids=idx[best>=.5].unique()
                    if cat==1 and self.number in (67,69):
                        keep=idx[best>=.35].unique()
                        if len(keep):
                            target=tr[owner[keep]];fit=paired_iou(b[keep],target)
                            start=paired_iou(base['boxes'][m][keep],target)
                            err=(b[keep][:,[1,3]]-target[:,[1,3]])/(target[:,3]-target[:,1]).clamp_min(1)[:,None]
                            terms.append(F.smooth_l1_loss(err,torch.zeros_like(err),beta=.04)+
                                         .4*(1-fit).mean()+.4*(start-fit).relu().mean())
                if self.number!=67:
                    logit=o['scores'][m].clamp(1e-5,1-1e-5).logit()
                    bins[cat][1].append(logit[ids])
                    bins[cat][0].append(logit[q<.20])
        for neg,pos in bins:
            if not neg:continue
            bg=torch.cat(neg);fg=torch.cat(pos)
            if len(bg):
                bg=bg.topk(min(len(bg),max(4,2*len(fg)))).values
                terms.append(.3*F.softplus(bg).mean())
            if len(fg):terms.append(.3*F.softplus(-fg).mean())
            if len(bg) and len(fg):terms.append(F.softplus(.35+bg[None,:]-fg[:,None]).mean())
        zero=next(p for p in self.parameters() if p.requires_grad).reshape(-1)[:0].sum()
        return zero+(torch.stack(terms).mean() if terms else 0.)

    def loss(self,samples,shape):
        return self.cached_loss([(gt,self.encode(d,ev,shape),-2) for d,gt,ev in samples])
