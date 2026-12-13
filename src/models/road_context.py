"""GEN1 scene-conditioned scoring and a width-only, confidence-guided pedestrian readout."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou
from models.precision_readout import PrecisionReadout
from models.foreground_refinement import shift_score,paired_iou
from models.postfusion_head import projection

def robust_fit(x,y):
    weight=torch.ones_like(y)
    for _ in range(6):
        root=weight.sqrt()
        beta=torch.linalg.lstsq(x*root[:,None],y*root).solution
        residual=y-x@beta
        scale=(residual-residual.median()).abs().median().clamp_min(.07)*1.4826
        weight=(1.35*scale/residual.abs().clamp_min(.001)).clamp_max(1.)
    return beta,scale

class RoadContextHead(nn.Module):
    uses_views=True

    def __init__(self,n):
        super().__init__()
        self.base=PrecisionReadout(54).requires_grad_(False)
        self.score_heads=nn.ModuleList(projection(16,1) for _ in range(2))
        self.register_buffer('height_fit',torch.zeros(2,2))
        self.register_buffer('width_fit',torch.zeros(2,3))
        self.register_buffer('scales',torch.ones(2,2))
        self.localize=n==58
        if self.localize:
            self.score_heads.requires_grad_(False)
            self.width_gate=projection(17,1)

    @torch.no_grad()
    def fit_prior(self,train,shape):
        for c in (0,1):
            b=torch.cat([gt['boxes'][gt['labels']==c] for _,gt,_,_ in train])
            wh=(b[:,2:]-b[:,:2]).clamp_min(1).log()
            bottom=b[:,3]/shape[0]
            basis=torch.stack((torch.ones_like(bottom),bottom),1)
            self.height_fit[c],self.scales[c,0]=robust_fit(basis,wh[:,1])
            width_basis=torch.cat((basis,wh[:,1:2]),1)
            self.width_fit[c],self.scales[c,1]=robust_fit(width_basis,wh[:,0])

    def predict(self,det,evidence,shape,car_only_context=False):
        with torch.no_grad():
            parent=self.base(det,evidence,shape)
        b,s,c=(parent[k] for k in ('boxes','scores','labels'))
        wh=(b[:,2:]-b[:,:2]).clamp_min(1)
        logwh=wh.log()
        y=b[:,3]/shape[0]; x=(b[:,0]+b[:,2])/(2*shape[1])
        basis=torch.stack((torch.ones_like(y),y),1)
        logh=(basis*self.height_fit[c]).sum(1)
        logw=(torch.cat((basis,logwh[:,1:]),1)*self.width_fit[c]).sum(1)
        residual=torch.stack((logwh[:,1]-logh,logwh[:,0]-logw),1)
        residual=(residual/self.scales[c]).clamp(-4,4)
        votes=evidence[2]
        neigh=s.new_zeros((len(s),4))
        if len(s)>1:
            affinity=torch.exp(-((y[:,None]-y[None,:])/.12).square()-((x[:,None]-x[None,:])/.45).square())
            affinity=affinity*(s*votes[:,0])[None,:]
            affinity.fill_diagonal_(0)
            w,idx=affinity.topk(min(4,len(s)-1),1)
            weight=w/(.1+w.sum(1,keepdim=True))
            neigh=torch.cat(((weight[:,:,None]*residual[idx]).sum(1),w[:,:1],
                             (weight*(c[idx]==c[:,None])).sum(1,keepdim=True)),1)
        feat=torch.cat((basis[:,1:],(logwh/5),residual,residual.abs(),neigh,s[:,None],
                        votes[:,[0,2,5,7]]),1)
        scores=s.clone()
        for cat,head in enumerate(self.score_heads):
            if car_only_context and cat==1:continue
            sel=c==cat
            scores[sel]=shift_score(s[sel],.70*head(feat[sel]).flatten().tanh())
        out=b.clone();ped=c==1
        step=(logw[ped]-logwh[ped,0]).clamp(-.12,.12)
        # Use parent confidence and independent view support to bound the possible adjustment.
        step=step*(.25+.55*scores[ped].detach())*votes[ped,0]
        gate=s.new_zeros(len(step))
        if self.localize:
            gate=self.width_gate(torch.cat((feat[ped],step[:,None]),1)).flatten()
            dw=.5*wh[ped,0]*torch.expm1(gate.clamp(0,1)*step)
            out[ped,0]=b[ped,0]-dw
            out[ped,2]=b[ped,2]+dw
        return dict(boxes=out,scores=scores,labels=c),b,gate,step

    def forward(self,det,evidence,shape):
        return self.predict(det,evidence,shape)[0]

    def loss(self,samples,shape):
        terms=[]; buckets=[[[],[]],[[],[]]]
        for det,gt,ev in samples:
            pred,base,gate,step=self.predict(det,ev,shape)
            for c in ((1,) if self.localize else (0,1)):
                sel=pred['labels']==c; b=base[sel]
                if not len(b):continue
                truth=gt['boxes'][gt['labels']==c]
                q=b.new_zeros(len(b))
                if len(truth):
                    iou=box_iou(b,truth);q,owner=iou.max(1)
                    best,idx=iou.max(0)
                logit=pred['scores'][sel].clamp(1e-5,1-1e-5).logit()
                if self.localize:
                    if len(truth):
                        ids=idx[best>=.35].unique()
                        if len(ids):
                            box=b[ids]; target=truth[owner[ids]]
                            width=(box[:,2]-box[:,0])*.5
                            levels=box.new_tensor([0.,.25,.50,.75,1.])
                            grid=[]
                            for level in levels:
                                dw=width*torch.expm1(level*step[ids])
                                alt=box.clone(); alt[:,0]-=dw; alt[:,2]+=dw
                                grid.append(paired_iou(alt,target))
                            grid=torch.stack(grid,1)
                            v,k=grid.max(1)
                            optimal=torch.where(v>grid[:,0]+.002,levels[k],torch.zeros_like(v))
                            terms.append(F.smooth_l1_loss(gate[ids],optimal,beta=.15))
                    neg=(q<.1).nonzero().flatten()
                    if len(neg):
                        chosen=neg[logit[neg].topk(min(len(neg),3)).indices]
                        terms.append(.15*gate[chosen].square().mean())
                else:
                    if len(truth):buckets[c][1].append(logit[idx[best>=.50].unique()])
                    buckets[c][0].append(logit[q<.20])
        for neg,pos in buckets:
            if not neg:continue
            bg=torch.cat(neg);fg=torch.cat(pos) if pos else bg[:0]
            if len(bg):
                bg=bg.topk(min(len(bg),max(4,2*len(fg)))).values
                terms.append(.3*F.softplus(bg).mean())
            if len(fg):terms.append(.3*F.softplus(-fg).mean())
            if len(bg) and len(fg):terms.append(F.softplus(.35+bg[None,:]-fg[:,None]).mean())
        zero=next(p for p in self.parameters() if p.requires_grad).reshape(-1)[:0].sum()
        return zero+(torch.stack(terms).mean() if terms else 0.)
