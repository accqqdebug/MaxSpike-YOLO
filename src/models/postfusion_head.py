"""Task-specific GEN1 readouts on the same retained proposals used at inference."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou, roi_align


def recipe(number):
    # Scoring sees a long-window interior first, then context and shorter time scales.
    return {
        45: dict(score=(0,1), geometry="ped_x_width", car_center=True),
        46: dict(score=(0,1), geometry="ped_x_width", car_center=True, localization_score=True),
        40: dict(score=(0,1), geometry="ped_x_width"),
        41: dict(score=(0,1), geometry="ped_x_width", cap=.045),
        42: dict(score=(0,1), geometry="ped_x_width", cap=.045, protect=True),
        43: dict(score=(0,1), geometry="ped_x_width", cap=.045, protect=True, confidence=True),
        44: dict(score=(0,1), geometry="ped_x_width", cap=.045, protect=True, confidence=True, quality=True),
        30: dict(score=(0,)), 31: dict(score=(1,)), 32: dict(score=(0,1)),
        33: dict(score=(0,1),context=True),
        34: dict(score=(0,1),context=True,temporal=True),
        35: dict(geometry="ped_x"), 36: dict(geometry="ped_x_width"),
        37: dict(geometry="car_xy"),
        38: dict(score=(0,1),context=True,temporal=True,geometry="centers"),
        39: dict(score=(0,1),context=True,temporal=True,geometry="centers",aligned=True),
    }[int(number)]


def describe(event, short, det):
    """One 5x5 sample grid per retained detection. Coordinates are in input pixels."""
    boxes=det["boxes"].detach().float()
    long=event.detach().float().abs().sum(1).log1p()
    recent=short.detach().float().abs().sum(1).log1p()
    maps=torch.stack((long.mean(0),recent.mean(0),recent[-1]-recent[0]))[None]
    wh=(boxes[:,2:]-boxes[:,:2]).clamp_min(1.)
    expanded=torch.cat((boxes[:,:2]-.25*wh,boxes[:,2:]+.25*wh),dim=1)
    pooled=roi_align(maps,[expanded],(5,5),sampling_ratio=2,aligned=True)
    scale=wh.log()/5
    return pooled,scale


def projection(n_inputs, n_outputs):
    seq=nn.Sequential(nn.Linear(n_inputs,24),nn.SiLU(),nn.Linear(24,n_outputs))
    nn.init.zeros_(seq[-1].weight)
    nn.init.zeros_(seq[-1].bias)
    return seq


class ProposalHead(nn.Module):
    def __init__(self, number):
        super().__init__()
        self.cfg=recipe(number)
        nc=3 if self.cfg.get("temporal") else 1
        # Five interior statistics and optionally four exterior bands, per map.
        cls_dim=2+nc*(9 if self.cfg.get("context") else 5)
        self.classifiers=nn.ModuleDict({str(c):projection(cls_dim,1) for c in self.cfg.get("score",())})
        geometry=self.cfg.get("geometry")
        self.regressors=nn.ModuleDict()
        if geometry in ("ped_x","ped_x_width","centers"):
            self.regressors["1"]=projection(14,2 if geometry=="ped_x_width" else 1)
        if geometry in ("car_xy","centers") or self.cfg.get("car_center"):
            self.regressors["0"]=projection(14,2)

        self.localization_scores=nn.ModuleDict()
        if self.cfg.get("localization_score"):
            self.localization_scores=nn.ModuleDict({c:projection(17,1) for c in self.regressors})

    def localization_signal(self, category, evidence, boxes, refined):
        maps, scale=evidence
        inside=maps[:,:,1:4,1:4].mean((-1,-2))
        edges=torch.stack((maps[:,:,:,0].mean(-1),maps[:,:,:,-1].mean(-1),
                           maps[:,:,0,:].mean(-1),maps[:,:,-1,:].mean(-1)),dim=-1)
        wh=(boxes[:,2:]-boxes[:,:2]).clamp_min(1.)
        delta=(refined.detach()-boxes)/torch.cat((wh,wh),1)
        features=torch.cat((scale,(edges-inside[:,:,None]).flatten(1),delta[:,:2],delta[:,2:3]),1)
        return self.localization_scores[category](features).flatten()

    def forward(self, det, evidence, shape):
        z, scale=evidence
        boxes=det["boxes"].detach().float()
        scores=det["scores"].detach().float()
        labels=det["labels"]
        core=z[:,:,1:4,1:4]
        interior=torch.stack((core.mean((-1,-2)),core[:,:,1,1],core[:,:,:,0].mean(-1),
                              core[:,:,:,-1].mean(-1),core[:,:,0,:].mean(-1)),dim=2)
        sides=torch.stack((z[:,:,:,0].mean(-1),z[:,:,:,-1].mean(-1),
                           z[:,:,0,:].mean(-1),z[:,:,-1,:].mean(-1)),dim=2)
        nc=3 if self.cfg.get("temporal") else 1
        cls=[scale,interior[:,:nc].flatten(1)]
        if self.cfg.get("context"):
            cls.append((sides[:,:nc]-interior[:,:nc,:1]).flatten(1))
        cls=torch.cat(cls,dim=1)
        geo=torch.cat((scale,(sides-interior[:,:,:1]).flatten(1)),dim=1)
        corrected=boxes.clone()
        updated=scores.clone()
        for cat,readout in self.classifiers.items():
            sel=labels==int(cat)
            v=readout(cls[sel]).flatten().tanh()
            p=scores[sel]
            # Equivalent to adding v to log odds, exactly identity for v=0.
            odds_change=torch.expm1(v)
            updated[sel]=p+p*(1.-p)*odds_change/(1.+p*odds_change)
        for cat,readout in self.regressors.items():
            sel=labels==int(cat); b=boxes[sel]
            wh=(b[:,2:]-b[:,:2]).clamp_min(1.)
            v=self.cfg.get("cap", .12)*readout(geo[sel]).tanh()
            if self.cfg.get("confidence"):
                # Preserve high-confidence boxes, while decoupling the two gradients.
                v=v*(1.-.75*updated[sel].detach())[:,None]
            dx=wh[:,0]*v[:,0]
            dy=wh[:,1]*v[:,1] if cat=="0" else torch.zeros_like(dx)
            dw=.5*wh[:,0]*torch.expm1(v[:,1]) if cat=="1" and self.cfg["geometry"]=="ped_x_width" else torch.zeros_like(dx)
            proposal=b+torch.stack((dx-dw,dy,dx+dw,dy),dim=1)
            h,w=shape
            # A fused parent can already extend beyond the frame. Preserve its
            # coordinates at initialization and allow corrections toward the frame.
            lower=torch.minimum(b,torch.zeros_like(b))
            upper=torch.maximum(b,b.new_tensor([w,h,w,h]))
            corrected[sel]=torch.minimum(torch.maximum(proposal,lower),upper)
        for category in self.localization_scores:
            sel=labels==int(category)
            quality=self.localization_signal(category,(z[sel],scale[sel]),boxes[sel],corrected[sel])
            # Ranking uses a bounded quality correction; localization learns from its own targets.
            adjustment=(.45*quality.detach().tanh()).expm1()
            p=updated[sel]
            updated[sel]=p+p*(1-p)*adjustment/(1+p*adjustment)
        return dict(boxes=corrected,scores=updated,labels=labels)

    def loss(self, samples, shape):
        zero=next(self.parameters()).reshape(-1)[:0].sum()
        cls_terms=[]; reg_terms=[]; localization_terms=[]
        pos={c:[] for c in self.classifiers}; neg={c:[] for c in self.classifiers}
        for det,gt,ev in samples:
            out=self(det,ev,shape)
            for c in sorted(set(self.classifiers.keys())|set(self.regressors.keys())):
                pick=det["labels"]==int(c)
                boxes=det["boxes"][pick]; fitted=out["boxes"][pick]
                if not len(boxes):continue
                truth=gt["boxes"][gt["labels"]==int(c)].float()
                if len(truth):
                    iou=box_iou(boxes.detach().float(),truth)
                    quality,owner=iou.max(dim=1)
                    if c in self.regressors:
                        match=quality>=.35
                        if match.any():
                            norm=(boxes[match,2:]-boxes[match,:2]).detach().clamp_min(1.).repeat(1,2)
                            reg_terms.append(F.smooth_l1_loss((fitted[match]-truth[owner[match]])/norm,
                                                              torch.zeros_like(norm),beta=.05))
                            if self.cfg.get("protect"):
                                target=truth[owner[match]]
                                a=fitted[match]
                                inter=(torch.minimum(a[:,2:],target[:,2:])-torch.maximum(a[:,:2],target[:,:2])).clamp_min(0).prod(1)
                                union=(a[:,2:]-a[:,:2]).prod(1)+(target[:,2:]-target[:,:2]).prod(1)-inter
                                refined=inter/union.clamp_min(1.e-6)
                                reg_terms[-1]=reg_terms[-1]+(quality[match].detach()-refined).relu().mean()
                    if c in self.localization_scores:
                        # Balance easy and marginal positives within an image. Background
                        # discrimination already has its own classification objective.
                        keep=quality>=.25
                        if keep.any():
                            chosen=owner[keep]
                            fitted_iou=box_iou(fitted[keep].detach(),truth).gather(1,chosen[:,None]).flatten()
                            qlogit=self.localization_signal(c,tuple(item[pick][keep] for item in ev),
                                                           boxes[keep],fitted[keep])
                            quality_losses=[]
                            for band in (fitted_iou<.50,(fitted_iou>=.50)&(fitted_iou<.75),fitted_iou>=.75):
                                if band.any():
                                    quality_losses.append(F.binary_cross_entropy_with_logits(qlogit[band],
                                                          ((fitted_iou[band]-.50)/.40).clamp(0,1)))
                            localization_terms.append(.25*torch.stack(quality_losses).mean())
                    if self.cfg.get("aligned") or self.cfg.get("quality"):
                        iou=box_iou(fitted.detach().float(),truth)
                        quality=iou.amax(1)
                else:
                    quality=boxes.new_zeros(len(boxes))
                if c in self.classifiers:
                    logit=out["scores"][pick].clamp(1.e-5,1-1.e-5).logit()
                    if len(truth):
                        # One candidate per object avoids rewarding duplicate proposals.
                        best_q,best=iou.max(0)
                        selected=best[best_q>=.50].unique()
                        if len(selected):pos[c].append(logit[selected])
                    if self.cfg.get("quality") and c in self.regressors and len(truth):
                        matched=quality>=.35
                        if matched.any():
                            cls_terms.append(.20*F.binary_cross_entropy_with_logits(logit[matched],quality[matched].detach()))
                    if (quality<.10).any():neg[c].append(logit[quality<.10])
        for c in self.classifiers:
            if pos[c] and neg[c]:
                good=torch.cat(pos[c]);bad=torch.cat(neg[c])
                bad=bad.topk(min(len(bad),max(4,2*len(good)))).values
                cls_terms.append(F.softplus(.35+bad[None,:]-good[:,None]).mean())
        return zero+(torch.stack(localization_terms).mean() if localization_terms else 0.)+(torch.stack(cls_terms).mean() if cls_terms else 0.)+(torch.stack(reg_terms).mean() if reg_terms else 0.)
