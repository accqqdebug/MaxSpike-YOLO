"""Paper-shaped FCBR on actual YOLO task features, with training-only capture."""
import torch
from torch.nn import functional as F

class NativeBranchCapture:
    def __init__(self,model):
        self.enabled=False;self.reference=[];self.features={};self.handles=[]
        head=model.model[-1]
        self.handles.append(head.register_forward_pre_hook(self.shared))
        for kind,name in [('cls','cv3'),('reg','cv2')]:
            for i,branch in enumerate(getattr(head,name)):
                self.handles.append(branch[-1].register_forward_pre_hook(self.branch(kind+'_'+str(i))))
    def shared(self,module,args):
        if self.enabled:self.reference=[x.detach() for x in args[0]];self.features.clear()
    def branch(self,key):
        def capture(module,args):
            if self.enabled:self.features[key]=args[0]
        return capture
    def clear(self):self.reference.clear();self.features.clear()
    def close(self):
        for handle in self.handles:handle.remove()
        self.clear()


def native_branch_fcbr(capture,groups=8,order=4,cutoff=.30):
    """Grouped complex discrepancy + high-band complementarity, paper Eqs14-19.
    Current static COCO tensors have T=1; native task channels remain untouched.
    Reference is the common pyramid input, without adding a shared bottleneck.
    """
    terms=[];details=[]
    def spectrum(x):
        b,c,h,w=x.shape
        if c%groups:raise ValueError('Feature channels must be divisible by FCBR groups')
        return torch.fft.rfft2(x.float().reshape(b,groups,c//groups,h,w).mean(2),norm='ortho')
    for i,reference in enumerate(capture.reference):
        target=spectrum(reference.detach());cls=spectrum(capture.features['cls_'+str(i)]);reg=spectrum(capture.features['reg_'+str(i)])
        h,w=reference.shape[-2:]
        fy=torch.fft.fftfreq(h,device=reference.device)[:,None]/.5;fx=torch.fft.rfftfreq(w,device=reference.device)[None,:]/.5
        radius=(fx.square()+fy.square()).sqrt();low=(1+(radius/(.5*cutoff)).pow(2*order)).rsqrt();high=1-low
        def discrepancy(a,mask):
            return ((a-target).abs()*mask).sum((-2,-1))/((a.abs()+target.abs())*mask).sum((-2,-1)).clamp_min(1e-8)
        al=discrepancy(cls,low);ah=discrepancy(reg,high)
        cosine=F.cosine_similarity((cls.abs()*high).flatten(2),(reg.abs()*high).flatten(2),dim=-1,eps=1e-8)
        terms.append((al+ah+.05*cosine).mean())
        details.append({'scale':i,'cls_channels':capture.features['cls_'+str(i)].shape[1],'reg_channels':capture.features['reg_'+str(i)].shape[1],'low_alignment':float(al.detach().mean()),'high_alignment':float(ah.detach().mean()),'high_complementarity':float(cosine.detach().mean())})
    return torch.stack(terms).mean(),details
