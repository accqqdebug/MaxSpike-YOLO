import torch
from torch import nn
from pathlib import Path
from spectral_readout import descriptors
from view_consensus import candidates
def model():
    m=nn.Sequential(nn.Linear(20,36),nn.SiLU(),nn.Linear(36,8))
    nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    return m

def motion(b,m):
    wh=(b[:,2:]-b[:,:2]).clamp_min(2)
    mw=(m[:,2:]-m[:,:2]).clamp_min(2)
    delta_center=(m[:,:2]+m[:,2:]-b[:,:2]-b[:,2:])*.5/wh
    delta_size=(mw/wh).log()
    return torch.cat((delta_center,delta_size),1).clamp(-.35,.35)

def correction(mod,x,b,m,family,mu,sd):
    d=motion(b,m)
    parts=x[:,[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,16]].clone()
    if family!='band_axis':parts[:,12:]=0
    z=(torch.cat((parts,d),1)-mu)/sd
    c=x[:,1].long();idx=torch.arange(len(x),device=x.device)
    coef=.60+1.5*mod(z.clamp(-5,5)).reshape(-1,2,4)[idx,c].tanh()
    return d*coef

def transform(b,d):
    wh=(b[:,2:]-b[:,:2]).clamp_min(2);center=(b[:,2:]+b[:,:2])*.5+d[:,:2]*wh
    span=wh*d[:,2:].clamp(-.35,.35).exp()*.5
    y=torch.cat([center-span,center+span],1)
    return torch.stack((y[:,0].clamp(0,304),y[:,1].clamp(0,240),y[:,2].clamp(0,304),y[:,3].clamp(0,240)),1)
class ScreenedAxis(nn.Module):
    def __init__(self):
        super().__init__()
        state=torch.load(Path(__file__).resolve().parents[1]/'screening/axis_weights/band_train.pt',map_location='cpu',weights_only=False)
        self.net=model()
        self.net.load_state_dict(state['model'])
        self.net.requires_grad_(False)
        self.register_buffer('mu',state['mu'])
        self.register_buffer('sd',state['sd'])
    @torch.no_grad()
    def forward(self,det,views,event,short):
        boxes=det['boxes'].float()
        if not len(boxes):return det
        fields=(descriptors(event,boxes),descriptors(short,boxes))
        b,c,p,m,x=candidates(det,views,event,short,retained_features=fields)
        delta=correction(self.net,x,b,m,'band_train',self.mu,self.sd)
        return dict(det,boxes=transform(b,.5*delta))
