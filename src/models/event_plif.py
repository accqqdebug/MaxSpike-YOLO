import torch
from torch import nn
from spikingjelly.activation_based import surrogate


class EventPLIF(nn.Module):
    """Causal membrane dynamics at an SSD pyramid output, reset per event window."""
    def __init__(self,channels,mode,gain=1.):
        super().__init__()
        self.weight=nn.Parameter(torch.zeros(6 if mode=="motion" else 12 if mode=="scale_bank" else 8 if mode=="class_bank" else 7 if mode=="phase_split" else (6 if mode=="membrane_box" else 4),channels))
        if mode in ('conditioned','conditioned_backbone'):
            width=max(8,channels//8)
            self.current_in=nn.Conv2d(channels,width,1,bias=False)
            self.local_current=nn.Conv2d(width,width,3,padding=1,groups=width,bias=False)
            self.response=nn.Conv2d(width,2*channels,1,bias=False)
            nn.init.zeros_(self.response.weight)
        self.mode=mode
        self.gain=gain
        self.spike=surrogate.Sigmoid(alpha=4.)

    def input_charge(self,x):
        # Process each polarity/sub-bin separately at the native event resolution.
        w=self.weight.float().tanh()[:,:,None,None]
        membrane=0.
        out=[]
        for frame in x.unbind():
            events=frame.float()
            density=events.log1p()
            neighborhood=torch.nn.functional.avg_pool2d(density,3,1,1,count_include_pad=False)
            drive=density+neighborhood*.5
            leak=(w[0]-1.).sigmoid()
            membrane=membrane+leak*(drive-membrane)
            z=self.spike(membrane-(1.+.45*w[1]))
            gain=1.+.45*w[2]*(z-neighborhood.tanh())
            readout=events*gain+.35*w[3]*membrane.tanh()
            out.append(readout.clamp_min(0).to(frame.dtype))
            membrane=membrane*(1.-z)
        return torch.stack(out)

    def follow_motion(self,previous,current,state):
        # Each membrane can draw charge from a spatial neighbor at the previous time.
        h,w=current.shape[-2:]
        offsets=[(1,1),(1,0),(1,2),(0,1),(2,1)]
        padded=torch.nn.functional.pad(previous,(1,1,1,1),mode="replicate")
        current_key=torch.nn.functional.normalize(current.detach(),dim=1,eps=1e-4)
        sim=[]
        for y,x in offsets:
            key=torch.nn.functional.normalize(padded[:,:,y:y+h,x:x+w],dim=1,eps=1e-4)
            sim.append((key*current_key).sum(1))
        weights=(torch.stack(sim,1)*8.).softmax(1)
        padded_state=torch.nn.functional.pad(state,(1,1,1,1),mode="replicate")
        return sum(weights[:,i:i+1]*padded_state[:,:,y:y+h,x:x+w] for i,(y,x) in enumerate(offsets))

    def multi_timescale(self,x):
        # Three independent membranes at each location. Each resets only on its own spike.
        fixed=fast=slow=torch.zeros_like(x[0],dtype=torch.float32)
        weights=self.weight.float().tanh()[:,:,None,None]
        fast_leak=torch.sigmoid(.5+weights[0])
        slow_leak=torch.sigmoid(-2.3+weights[1])
        result=[]
        car=ped=0.
        for frame in x.unbind():
            current=frame.float()
            fixed=fixed+.25*(current-fixed)
            fast=fast+fast_leak*(current-fast)
            slow=slow+slow_leak*(current-slow)
            z=self.spike(fixed-1.)
            quick=self.spike(fast-1.)
            sustained=self.spike(slow-1.)
            # A transient is informative where the fast/slow neurons disagree.
            diff=(quick-sustained).abs().detach() if self.mode=='contrast_bank' else 1.
            out=z+diff*(weights[2]*(quick-z)+weights[3]*(sustained-z))*.5
            if self.mode in ("class_bank","scale_bank"):
                fast_delta=quick-z;slow_delta=sustained-z
                car=car+.5*(weights[4]*fast_delta+weights[5]*slow_delta)
                ped=ped+.5*(weights[6]*fast_delta+weights[7]*slow_delta)
                if self.mode=="scale_bank":
                    energy=current.detach().abs().mean(1,keepdim=True)
                    near=torch.nn.functional.avg_pool2d(energy,3,1,1,count_include_pad=False)
                    wide=torch.nn.functional.avg_pool2d(energy,7,1,3,count_include_pad=False)
                    contrast=(near-wide)/(near+wide+.01)
                    car=car+.5*contrast*(weights[8]*fast_delta+weights[9]*slow_delta)
                    ped=ped+.5*contrast*(weights[10]*fast_delta+weights[11]*slow_delta)
            result.append(out.to(frame.dtype))
            fixed=fixed*(1.-z);fast=fast*(1.-quick);slow=slow*(1.-sustained)
        if self.mode in ("class_bank","scale_bank"):self.class_delta=(car/len(result),ped/len(result))
        return torch.stack(result)

    def forward(self,x):
        if self.mode=="input_charge":return self.input_charge(x)
        if self.mode in ('time_bank','contrast_bank','class_bank','scale_bank'):
            return self.multi_timescale(x)
        state=torch.zeros_like(x[0],dtype=torch.float32)
        activity=None
        filtered=0.
        membrane_sum=0.
        box_phase=0.
        spikes=[]
        w=self.weight.float().tanh()[:,:,None,None]
        for step,frame in enumerate(x.unbind()):
            current=frame.float()
            rate=current.detach().abs().mean((-2,-1),keepdim=True)
            change=torch.zeros_like(rate) if activity is None else ((rate-activity)/(rate+activity+.01)).clamp(-1,1)
            if self.mode in ('local','refractory'):
                local=current.detach().abs().mean(1,keepdim=True)
                local=torch.nn.functional.avg_pool2d(local,3,1,1,count_include_pad=False)
                spatial=(local-rate.mean(1,keepdim=True))/(local+rate.mean(1,keepdim=True)+.01)
                change=.5*(change+spatial)
            activity=rate if activity is None else .7*activity+.3*rate
            leak=torch.sigmoid(-1.098612289+w[0]+self.gain*w[1]*change)
            threshold=1. if self.mode=='leak' else 1.+.35*w[2]*change+.25*w[3]*filtered
            if self.mode in ('conditioned','conditioned_backbone'):
                voltage=self.current_in(current)
                recent=torch.zeros_like(voltage) if step==0 else previous_voltage
                innovation=voltage-recent
                previous_voltage=voltage
                trace=voltage if step==0 else .75*trace+.25*voltage
                a,h=self.response(torch.nn.functional.silu(self.local_current(innovation)+trace)).chunk(2,dim=1)
                leak=(leak.logit()+a.tanh()).sigmoid()
                threshold=threshold+.2*h.tanh()
            if self.mode=='motion':
                if step:
                    aligned=self.follow_motion(previous_frame,current,state)
                    state=state+.7*w[4]*(aligned-state)
                    threshold=threshold+.15*w[5]*change
                previous_frame=current.detach()
            state=state+leak*(current-state)
            z=self.spike(state-threshold)
            if self.mode=="membrane_box":
                # Preserve graded near-threshold contours for localization.
                membrane_sum=membrane_sum+(state/threshold.clamp_min(.3)).tanh()
            state=state*(1-z)
            if self.mode=="phase_split":
                phase=2*step/max(len(x)-1,1)-1
                curvature=phase**2-(len(x)+1)/(3*max(len(x)-1,1))
                cls_mod=.4*w[4]*phase
                box_phase=box_phase+z*(.4*w[5]*phase+.3*w[6]*curvature-cls_mod)
                z=z*(1.+cls_mod)
            if self.mode=="phase":
                z=z*(1.+.4*w[3]*(2*step/max(len(x)-1,1)-1))
            filtered=.65*filtered+.35*(z.detach() if self.mode=="refractory" else z.detach().mean((-2,-1),keepdim=True))
            spikes.append(z.to(frame.dtype))
        if self.mode=="membrane_box":
            level=membrane_sum/len(spikes)
            detail=level-torch.nn.functional.avg_pool2d(level,3,1,1,count_include_pad=False)
            self.box_delta=.5*(w[4]*level+w[5]*detail)
        if self.mode=="phase_split":self.box_delta=box_phase/len(spikes)
        return torch.stack(spikes)
