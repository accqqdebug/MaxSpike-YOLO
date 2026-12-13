import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class EventPath(nn.Module):
    """Modulate an existing PAN edge before spike decoding, preserving T,B,C,H,W."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3))
        self.settings = json.loads(Path(__file__).with_name("pan_config.json").read_text())

        if self.settings.get("fusion") == "channel" or self.settings.get("pan_family") == "channel_context":
            self.channel_gain = nn.Linear(3, 8, bias=False)
            nn.init.zeros_(self.channel_gain.weight)

        if self.settings.get("pan_family") == "residual_lateral":
            self.lateral_coeff = nn.Linear(3,1,bias=False)
            self.transfer = nn.Linear(1,1,bias=False)
            nn.init.zeros_(self.transfer.weight)

    def forward(self, lateral, path):
        signal = path.detach().float().abs().mean(dim=2, keepdim=True)
        previous = torch.cat((signal[:1], signal[:-1]), dim=0)
        if self.settings["history"] == 2 and len(signal) > 1:
            previous = (previous + torch.cat((previous[:1], previous[:-1]), dim=0)) * .5
        local = F.avg_pool2d(signal.flatten(0,1), 3, stride=1, padding=1,
                             count_include_pad=False).reshape_as(signal)
        side = lateral.detach().float().abs().mean(dim=2, keepdim=True)
        def contrast(left, right):
            return (left - right) / (left + right + .01)
        raw = self.weight[0]*contrast(signal,previous) + self.weight[1]*contrast(signal,local)
        raw = raw + self.weight[2]*contrast(signal,side)
        if self.settings.get("fusion") == "channel" or self.settings.get("pan_family") == "channel_context":
            # Preserve the dynamic range in each of eight channel groups.
            t, b, c, h, w = path.shape
            groups = self.channel_gain.out_features
            grouped = path.detach().float().reshape(t,b,groups,c//groups,h,w).abs().mean(3)
            group_past = torch.cat((grouped[:1],grouped[:-1]), dim=0)
            scales = self.channel_gain.weight.float()
            gate = (contrast(grouped,group_past) * scales[:,0,None,None] +
                    contrast(grouped,signal) * scales[:,1,None,None] +
                    contrast(grouped,side) * scales[:,2,None,None])
            if self.settings.get("pan_family") == "channel_context":
                temporal = contrast(signal,previous)
                if self.settings["context"] == "coherence":
                    near = F.avg_pool2d(temporal.flatten(0,1),3,1,1,count_include_pad=False).reshape_as(signal)
                    reliability = temporal*near
                else:
                    reliability = temporal.abs()
                raw = raw * (1 + self.settings["context_gain"]*reliability)
                gate = gate*self.settings["mix"]
            raw = (raw + gate).repeat_interleave(c//groups,dim=2)
        family = self.settings.get("pan_family")
        strength = self.settings.get("strength",0.)
        if family == "paired_scales":
            # Use the original fitted settings of one mechanism on each scale range.
            region = "fine" if self.path_index < 2 else "coarse"
            family, strength = self.settings[region]
        if family == "temporal":
            raw = raw * (1 + strength*contrast(signal,previous).abs())
        elif family == "spatial":
            raw = raw * (1 + strength*contrast(signal,local).abs())
        elif family == "lateral":
            raw = raw * (1 + strength*contrast(side,signal))
        elif family == "bounded":
            raw = raw / (1 + strength*raw.abs())
        elif family == "persistent":
            raw = raw * (1 - strength*contrast(signal,previous).abs())
        if family in ("agreement", "onset", "offset", "coherence", "edge_hold", "innovation"):
            temporal = contrast(signal,previous)
            spatial = contrast(signal,local)
            if family == "agreement":
                mod = temporal * contrast(side, torch.cat((side[:1],side[:-1])))
            elif family == "onset":
                mod = temporal.clamp_min(0)
            elif family == "offset":
                mod = (-temporal).clamp_min(0)
            elif family == "coherence":
                smooth = F.avg_pool2d(temporal.flatten(0,1),3,1,1,count_include_pad=False).reshape_as(signal)
                mod = temporal * smooth
            elif family == "edge_hold":
                mod = spatial.abs() * (1-temporal.abs())
            else:
                prior_spatial = torch.cat((spatial[:1],spatial[:-1]))
                mod = .5*(spatial-prior_spatial)
            raw = raw*(1+strength*mod)
        if family == "scale_agreement" and self.path_index in self.settings["edges"]:
            # Let agreeing lateral and bottom-up spatial detail reinforce the gate.
            side_local = F.avg_pool2d(side.flatten(0,1),3,1,1,count_include_pad=False).reshape_as(side)
            agreement = contrast(side,side_local)*contrast(signal,local)
            raw = raw*(1+strength*agreement)
        change = (self.settings["gain"] * raw.tanh()).to(path.dtype)
        if family == "detail_mix":
            smooth=F.avg_pool2d(path.flatten(0,1),3,1,1,count_include_pad=False).reshape_as(path)
            return lateral*(1-change) + path + change*(path-strength*smooth)
        kind = self.settings.get("fusion", "bottom")
        if family == "residual_lateral":
            w = self.lateral_coeff.weight.flatten()
            alt = w[0]*contrast(signal,previous) + w[1]*contrast(signal,local) + w[2]*contrast(signal,side)
            alt = alt*(1+self.settings["lateral_strength"]*contrast(side,signal))
            alt = (self.settings["gain"]*alt.tanh()).to(path.dtype)
            fraction = self.transfer.weight[0,0].clamp(0.,.5).to(path.dtype)
            change = change + fraction*(alt-change)
        if kind == "balanced":
            # Positive complementary weights preserve their sum at every time and position.
            return lateral * (1 - change) + path * (1 + change)
        if kind in ("detail", "aligned_detail"):
            coarse = F.avg_pool2d(path.flatten(0, 1), 3, 1, 1,
                                  count_include_pad=False).reshape_as(path)
            return lateral + path + change * (path - coarse)
        return lateral + path * (1 + change)

class FinePathAlignment(nn.Module):
    """Align the top-down path at S3 using local evidence from this and the previous bin."""
    def __init__(self):
        super().__init__()
        self.offset = nn.Conv2d(4, 2, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, lateral, path):
        time, batch, channels, height, width = path.shape
        fine = lateral.detach().float().abs().mean(2, keepdim=True)
        coarse = path.detach().float().abs().mean(2, keepdim=True)
        past = torch.cat((fine[:1], fine[:-1]))
        contrast = (fine - coarse) / (fine + coarse + .01)
        motion = (fine - past) / (fine + past + .01)
        cues = torch.cat((fine.log1p(), coarse.log1p(), contrast, motion), 2).flatten(0, 1)
        offsets = .75*self.offset(cues).float().tanh().permute(0,2,3,1)
        x = (torch.arange(width,device=path.device,dtype=torch.float32)+.5)*(2/width)-1
        y = (torch.arange(height,device=path.device,dtype=torch.float32)+.5)*(2/height)-1
        yy, xx = torch.meshgrid(y,x,indexing='ij')
        grid = torch.stack((xx,yy),dim=-1).expand(time*batch,-1,-1,-1)
        shift = offsets * offsets.new_tensor((2/width,2/height))
        features = path.flatten(0,1).float()
        def sample(coords):
            return F.grid_sample(features,coords,padding_mode='border',align_corners=False)
        delta = (sample(grid + shift) - sample(grid)).reshape_as(path)
        return lateral + path + delta.to(path.dtype)
