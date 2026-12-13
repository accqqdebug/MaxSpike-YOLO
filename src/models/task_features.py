from pathlib import Path
import json,os
import torch
from torch import nn
from torch.nn import functional as F

def head_settings():
    path=Path(os.environ.get("GEN1_HEAD_PROFILE", Path(__file__).with_name("head_config.json")))
    return json.loads(path.read_text())

class SharedSpikeBottleneck(nn.Module):
    """Per-timestep shared 1x1 projection, upstream of the existing output PLIF."""
    def __init__(self, channels, width):
        super().__init__()
        from spikingjelly.activation_based import surrogate
        self.project=nn.Conv2d(channels,width,1,bias=False)
        self.norm=nn.GroupNorm(4,width)
        self.fire=surrogate.ATan()
        self.restore=nn.Conv2d(width,channels,1,bias=False)
        nn.init.zeros_(self.restore.weight)

    def forward(self, sequence):
        flat=sequence.flatten(0,1)
        spikes=self.fire(self.norm(self.project(flat))-1.)
        delta=self.restore(spikes).reshape_as(sequence)
        return sequence+.25*delta

class TaskFeatures(nn.Module):
    def __init__(self, channels, localization, anchors=None, coder_weights=None):
        super().__init__()
        cfg=head_settings()
        self.gain=cfg['gain']
        self.within_target_rank = cfg.get("within_target_rank", 0.0) if not localization else 0.0
        self.car_calibration=cfg.get("car_calibration",0.) if not localization else 0.
        if self.car_calibration:
            with torch.random.fork_rng(devices=[]):
                self.car_rank_map=nn.Conv2d(channels,anchors,1,bias=False)
                nn.init.zeros_(self.car_rank_map.weight)
        self.quality_classes=tuple(cfg.get("quality_classes",())) if not localization else ()
        self.quality_objective=cfg.get("quality_objective","iou")
        if self.quality_classes:
            from models.class_refinement import ClassQuality
            with torch.random.fork_rng(devices=[]):
                self.class_quality=ClassQuality(channels,anchors,self.quality_classes)
        self.ped_border=cfg.get("ped_border") if localization else None
        self.localization=localization
        self.car_gain=cfg.get('car_gain',1.)
        self.box_guidance=cfg.get('box_guidance',False) and localization
        self.quality_gain = cfg.get("quality_gain", 0.) if localization else 0.
        if self.quality_gain:
            self.quality = nn.Conv2d(channels, anchors, 1)
            nn.init.zeros_(self.quality.weight)
            nn.init.zeros_(self.quality.bias)
        self.directional = localization and cfg.get("directional",False)
        if self.directional:
            self.axis_mix = nn.Conv2d(2*cfg["width"], cfg["width"],1,bias=False)
            nn.init.zeros_(self.axis_mix.weight)
        self.class_readout=cfg.get("class_readout",False) and not localization
        self.ped_width=cfg.get("ped_width",False) and localization
        if self.ped_width:
            self.width_offset=nn.Conv2d(channels,anchors,1,bias=False)
            nn.init.zeros_(self.width_offset.weight)
            self.width_limit=.12*coder_weights[2]
        self.geometry_mode=cfg.get("geometry_mode") if localization else None
        if self.geometry_mode:
            # SSD predicts encoded center offsets and log-size offsets, in that order.
            wx,wy,ww,wh=coder_weights
            center=1. if self.geometry_mode=="all" else 0.
            self.register_buffer("limits",torch.tensor([.04*wx*center,.04*wy*center,.15*ww,.15*wh]))
        self.project=nn.Conv2d(channels,cfg['width'],1)
        self.spatial=nn.Conv2d(cfg['width'],cfg['width'],3,padding=1,groups=cfg['width'])
        self.readout=nn.Conv2d(cfg['width'],4*anchors if self.geometry_mode else channels,1,bias=False)
        nn.init.zeros_(self.readout.weight)
        if self.class_readout:
            self.ped_readout=nn.Conv2d(cfg["width"],channels,1,bias=False)
            nn.init.zeros_(self.ped_readout.weight)

        self.border_gain = cfg.get("border_gain", 0.0) if localization else 0.0
        if self.ped_border:self.border_gain=.10
        if self.border_gain:
            # Keep the shared pilot initialization identical to the paired control.
            with torch.random.fork_rng(devices=[]):
                self.border_map = nn.Conv2d(channels, 4, 1, bias=False)
                nn.init.zeros_(self.border_map.weight)

    def border_correction(self, features, coarse, anchor, box_coder, image_shape):
        """Sample the four edge midpoints and return a residual in SSD coder units."""
        batch, count, _ = coarse.shape
        with torch.no_grad():
            priors = anchor.float().expand(batch, count, 4)
            boxes = box_coder.decode_single(coarse.detach().float().reshape(-1,4),
                                            priors.reshape(-1,4)).reshape(batch,count,4)
            left, top, right, bottom = boxes.unbind(-1)
            cx, cy = .5*(left+right), .5*(top+bottom)
            xs = torch.stack((left,cx,right,cx),1)
            ys = torch.stack((cy,top,cy,bottom),1)
            h,w = image_shape
            grid = torch.stack((2*xs/w-1,2*ys/h-1),-1).reshape(batch*4,count,1,2)
            ratio = (boxes[:,:,2:]-boxes[:,:,:2]) / (priors[:,:,2:]-priors[:,:,:2]).clamp_min(1.e-6)
        maps = self.border_map(features).float()
        sampled = F.grid_sample(maps.reshape(batch*4,1,*maps.shape[-2:]), grid,
                                align_corners=False, padding_mode="border")
        dl,dt,dr,db = (self.border_gain*sampled.reshape(batch,4,count).tanh()).unbind(1)
        if self.ped_border=="horizontal":
            dt,db=torch.zeros_like(dt),torch.zeros_like(db)
        elif self.ped_border=="vertical":
            dl,dr=torch.zeros_like(dl),torch.zeros_like(dr)
        wx,wy,ww,wh = box_coder.weights
        return torch.stack((wx*.5*(dl+dr)*ratio[:,:,0], wy*.5*(dt+db)*ratio[:,:,1],
                            ww*torch.log1p(dr-dl), wh*torch.log1p(db-dt)),dim=-1).to(coarse.dtype)

    def forward(self,x,category=None,objectness=None):
        fine=self.project(x)
        context=F.avg_pool2d(fine,3,1,1,count_include_pad=False)
        task=fine-context if self.localization else context
        hidden=fine+self.spatial(task)
        if self.directional:
            pad=F.pad(fine,(1,1,1,1),mode="replicate")
            dx=(pad[:,:,1:-1,2:]-pad[:,:,1:-1,:-2])*.5
            dy=(pad[:,:,2:,1:-1]-pad[:,:,:-2,1:-1])*.5
            hidden=hidden+self.axis_mix(torch.cat((dx,dy),dim=1))
        readout=self.ped_readout if self.class_readout and category==1 else self.readout
        update=readout(F.silu(hidden))
        if self.geometry_mode:
            return self.gain*update.tanh()
        if not self.localization and category == 0:
            update=update*self.car_gain
        if self.box_guidance and objectness is not None:
            update=update*(.25+.75*objectness)
        return x+self.gain*update
