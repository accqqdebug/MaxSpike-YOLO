"""Training-only frequency losses for the complete GEN1 detector and its 0124 head."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torchvision.ops import box_iou


@dataclass(frozen=True)
class Trial:
    region: str = 'objects'
    axis: str = 'radial'
    time: str = 'uniform'
    representation: str = 'complex'
    levels: tuple = (1, 2)
    quality: str = ''
    hard: bool = False


# Relative to a common P4/P5 low-frequency classification, high-frequency regression loss.
TRIALS = {
  'region': {
    'all_rim': Trial(region='rim'),
    'car_rim': Trial(region='car_rim'),
    'car_vertical_edges': Trial(region='car_rim', axis='x'),
    'car_horizontal_edges': Trial(region='car_rim', axis='y'),
    'car_aspect_edges': Trial(region='car_rim', axis='aspect', time='coherent'),
  },
  'temporal': {
    'phase_reliable': Trial(time='coherent'),
    'phase_transient': Trial(time='transient'),
    'phase_amplitude': Trial(time='coherent', representation='magnitude'),
    'phase_supported': Trial(time='coherent', representation='phase'),
    'phase_pair_change': Trial(region='rim', time='paired', representation='hybrid'),
  },
  'spectrum': {
    'scale_fine': Trial(region='rim', levels=(0, 1)),
    'scale_coarse': Trial(region='car_rim', levels=(2,)),
    'scale_car_ped': Trial(region='class_scale', levels=(0, 1, 2)),
    'scale_motion': Trial(region='class_scale', levels=(0, 1, 2), time='coherent'),
    'scale_axis': Trial(region='class_scale', levels=(0, 1, 2), axis='aspect', representation='hybrid'),
  },
  'ranking': {
    'rank_car_box': Trial(region='car_rim', quality='car'),
    'rank_car_duplicate': Trial(region='car_rim', quality='duplicate'),
    'rank_ped_background': Trial(region='objects', quality='background'),
    'rank_paired_quality': Trial(region='rim', quality='joint', time='paired'),
    'rank_coherent': Trial(region='car_rim', quality='joint', time='coherent', hard=True),
  },
  'joint': {
    'hard_complex': Trial(region='rim', hard=True),
    'hard_magnitude': Trial(region='rim', representation='magnitude', hard=True),
    'hard_phase': Trial(region='rim', representation='phase', time='coherent', hard=True),
    'hard_sparse_ped': Trial(region='class_scale', levels=(0, 1), hard=True, quality='background'),
    'hard_car_ped': Trial(region='class_scale', levels=(0, 1, 2), axis='aspect', time='paired',
                          representation='hybrid', quality='joint', hard=True),
  },
}


def region_mask(targets, shape, image_shape, level, trial):
    h,w=shape
    ih,iw=image_shape
    ref=targets[0]['boxes'];device=ref.device
    y=(torch.arange(h,device=device)+.5)*ih/h
    x=(torch.arange(w,device=device)+.5)*iw/w
    result=[]; aspects=[]
    for t in targets:
        boxes,labels=t['boxes'],t['labels']
        if trial.region=='car_rim':boxes=boxes[labels==0]
        if trial.region=='class_scale' and level!=1:boxes=boxes[labels==(1 if level==0 else 0)]
        if not len(boxes):
            result.append(ref.new_zeros(h,w));aspects.append(ref.new_tensor(.5));continue
        wh=(boxes[:,2:]-boxes[:,:2]).clamp_min(1)
        center=(boxes[:,:2]+boxes[:,2:])*.5
        dx=(x[None,:]-center[:,0,None])/(.5*wh[:,0,None]+iw/w)
        dy=(y[None,:]-center[:,1,None])/(.5*wh[:,1,None]+ih/h)
        distance=torch.maximum(dx.abs()[:,None,:],dy.abs()[:,:,None])
        if trial.region=='objects':mask=torch.exp(-distance.square())
        else:mask=torch.exp(-((distance-1)/.42).square())
        result.append(mask.amax(0))
        aspects.append((wh[:,0]/wh.sum(1)).median())
    return torch.stack(result)[:,None],torch.stack(aspects)[:,None,None,None]


def objective(z,ref,weight,trial):
    mag,refmag=z.abs(),ref.abs()
    amp=(mag-refmag).abs()
    complex_error=(z-ref).abs()
    if trial.representation=='phase':
        # Phase is ill-defined at low energy. Weight it by available signal in both spectra.
        phase=(1-(z*ref.conj()).real/(mag*refmag).clamp_min(1e-7)).clamp(0,2)
        error=.5*amp+.5*phase*torch.minimum(mag,refmag)
    elif trial.representation=='magnitude':error=amp
    elif trial.representation=='hybrid':error=.5*(complex_error+amp)
    else:error=complex_error
    if trial.hard:
        with torch.no_grad():
            strength=weight*error.detach()
            weight=weight*(.5+.5*strength/strength.amax((-2,-1),keepdim=True).clamp_min(1e-6))
    return ((weight*error).sum((-2,-1))/(weight*(mag+refmag)).sum((-2,-1)).clamp_min(1e-6)).mean()


def band_loss(model,events,short,targets,trial):
    from pyramid_fcbr import spectrum,motion_support
    cache={};handles=[]
    def record(key):
        def hook(_,inputs,value):cache.setdefault(key,[]).append(value)
        return hook
    try:
        for level in trial.levels:
            for side in ('classification_head','regression_head'):
                block=getattr(model.head,side).task_features[level]
                handles.append(block.register_forward_hook(record((level,side))))
        features,raw=model(events)
    finally:
        for h in handles:h.remove()
    losses=[]
    for level in trial.levels:
        base=features[level].detach().float()
        h,w=base.shape[-2:];device=base.device
        mask,aspect=region_mask(targets,(h,w),events.shape[-2:],level,trial)
        fy=torch.fft.fftfreq(h,device=device)[:,None];fx=torch.fft.rfftfreq(w,device=device)[None,:]
        radius=fx.square()+fy.square()
        low=1/(1+(radius.sqrt()/(.12 if level==0 else .09 if level==1 else .065)).pow(6))
        high=1-low
        if trial.axis!='radial':
            horizontal=fx.square()/radius.clamp_min(1e-8)
            axis={'x':horizontal,'y':1-horizontal,'aspect':aspect*horizontal+(1-aspect)*(1-horizontal)}[trial.axis]
            high=high*(.25+1.5*axis)
        if trial.time!='uniform':
            reliability=((motion_support(events,(h,w))-.25)/.75).clamp(0,1)
            if trial.time=='transient':reliability=1-reliability
            if trial.time=='paired':
                second=((motion_support(short,(h,w))-.25)/.75).clamp(0,1)
                reliability=(reliability*second).sqrt()
            high=high*(.20+.80*reliability)
        cls_ref=spectrum(base)
        cls=torch.stack([objective(spectrum(z),cls_ref,low,trial) for z in cache[level,'classification_head']]).mean()
        reg=cache[level,'regression_head'][0]
        edge=objective(spectrum(reg*mask),spectrum(base*mask),high,trial)
        losses.append(cls+edge)
    return features,raw,torch.stack(losses).mean()


def ranking_term(model,features,raw,targets,mode):
    """Car quality, same-object duplicate order, and high-scoring pedestrian background."""
    logits=raw['cls_logits'];zero=logits.sum()*0
    if not mode:return zero
    anchors=model.anchor_generator(features,model.args.image_shape)
    terms=[]
    for i,(a,t) in enumerate(zip(anchors,targets)):
        box=model.box_coder.decode_single(raw['bbox_regression'][i],a)
        with torch.no_grad():
            gt=t['boxes'];cats=t['labels']
            overlap=box_iou(box.detach(),gt)
            if len(gt):q,owner=overlap.max(1)
            else:q=logits.new_zeros(len(a));owner=q.long()
        if mode in ('car','duplicate','joint'):
            car=[]
            for j in torch.where(cats==0)[0]:
                ids=torch.where((q>=.3)&(owner==j))[0]
                if not len(ids):continue
                score=logits[i,ids,0]
                top=score.detach().topk(min(6,len(ids))).indices
                qi=q[ids[top]]
                if mode=='duplicate':
                    best=q[ids].argmax();bad=top[qi<q[ids[best]]-.12]
                    if len(bad):car.append(F.softplus(.15+score[bad]-score[best]).mean())
                else:
                    car.append(F.binary_cross_entropy_with_logits(score[top],qi))
            if car:terms.append(torch.stack(car).mean())
        if mode in ('background','joint'):
            ids=torch.where(q<.10)[0]
            if len(ids):
                value=logits[i,ids,1].topk(min(12,len(ids))).values
                terms.append(F.softplus(value).mean())
    return torch.stack(terms).mean() if terms else zero
