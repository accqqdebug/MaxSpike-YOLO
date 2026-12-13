from typing import Dict, List
import torch
import torch.nn as nn
from torch import Tensor
from models.SSD_utils import init_weights


from models.task_features import TaskFeatures

class SSDHead(nn.Module):
    def __init__(self, in_channels: List[int], num_anchors: List[int], num_classes: int, bn=True, args=None):
        super().__init__()
        self.classification_head = SSDClassificationHead(in_channels, num_anchors, num_classes, bn=bn)
        self.regression_head = SSDRegressionHead(in_channels, num_anchors, bn=bn, coder_weights=getattr(args,"box_coder_weights",(10.,10.,5.,5.)))

    def forward(self, x: List[Tensor]) -> Dict[str, Tensor]:
        logits=self.classification_head(x)
        boxes,quality=self.regression_head(x,class_logits=logits,with_quality=True)
        out={"bbox_regression":boxes,"cls_logits":logits}
        if quality is not None:out["head_iou"]=quality
        return out

class SSDScoringHead(nn.Module):
    def __init__(self, module_list: nn.ModuleList, num_columns: int):
        super().__init__()
        self.module_list = module_list
        self.num_columns = num_columns

    def forward(self, x: List[Tensor], category=None, class_logits=None, with_quality=False):
        all_results = []
        quality = []
        offset = 0

        for i, features in enumerate(x):
            block=self.task_features[i]
            confidence=None
            if block.box_guidance and class_logits is not None:
                n,_,h,w=features.shape
                anchors=self.module_list[i][-1].out_channels // self.num_columns
                count=h*w*anchors
                level=class_logits[:,offset:offset+count].detach().reshape(n,h,w,anchors,-1)
                confidence=level.amax(dim=(-2,-1)).sigmoid().unsqueeze(1)
                offset+=count
            adapted=block(features,category,confidence)
            if block.geometry_mode:
                # Run the parent predictor once, keeping its BatchNorm updates intact.
                results=self.module_list[i](features)
                n,_,h,w=results.shape
                delta=adapted.reshape(n,-1,4,h,w)*block.limits.to(adapted).view(1,1,4,1,1)
                if block.geometry_mode=="posterior_size":
                    assert class_logits is not None and not block.box_guidance
                    count=delta.shape[1]*h*w
                    scores=class_logits[:,offset:offset+count].detach().float().sigmoid()
                    ped=(scores[...,1]/scores.sum(-1).clamp_min(1e-6)).reshape(n,h,w,-1).permute(0,3,1,2)
                    dh=delta[:,:,3]*(.25+.75*ped.to(delta.dtype))
                    delta=torch.cat((delta[:,:,:3],dh.unsqueeze(2)),dim=2)
                    offset+=count
                results=results+delta.reshape_as(results)
            else:
                results=self.module_list[i](adapted)
            if block.ped_width:
                # Apply local horizontal edge evidence to log-width only, with a
                # separate detached foreground probability for every SSD anchor.
                n,_,h,w=results.shape
                raw=results.reshape(n,-1,4,h,w)
                count=h*w*raw.shape[1]
                ped=class_logits[:,offset:offset+count,1].detach().sigmoid()
                ped=ped.reshape(n,h,w,-1).permute(0,3,1,2)
                local=torch.nn.functional.avg_pool2d(adapted,(1,3),1,(0,1),count_include_pad=False)
                dw=block.width_limit*block.width_offset(adapted-local).tanh()*ped
                results=torch.cat((raw[:,:,:2],(raw[:,:,2]+dw).unsqueeze(2),raw[:,:,3:]),2).reshape_as(results)
                offset+=count
            if with_quality and block.quality_gain:
                # Match precisely the H,W,anchor order used by the SSD box decoder.
                q=block.quality(adapted.detach())
                quality.append(q.permute(0,2,3,1).reshape(q.shape[0],-1))

            # Permute output from (N, A * K, H, W) to (N, HWA, K).
            N, _, H, W = results.shape
            results = results.view(N, -1, self.num_columns, H, W)
            results = results.permute(0, 3, 4, 1, 2)
            results = results.reshape(N, -1, self.num_columns)  # Size=(N, HWA, K)

            all_results.append(results)

        values=torch.cat(all_results,dim=1)
        if with_quality:
            return values,torch.cat(quality,dim=1) if quality else None
        return values


class SSDClassificationHead(SSDScoringHead):
    def __init__(self, in_channels: List[int], num_anchors: List[int], num_classes: int, bn=True):
        cls_logits = nn.ModuleList()
        for channels, anchors in zip(in_channels, num_anchors):
            cls_logits.append(nn.Sequential(
                # nn.Dropout2d(p=0.2),s
                nn.ConstantPad2d(1, 0.),
                nn.BatchNorm2d(channels) if bn else nn.Identity(channels),
                nn.Conv2d(channels, num_classes * anchors, kernel_size=3, bias=False),
            ))
        cls_logits.apply(init_weights)
        super().__init__(cls_logits, num_classes)
        self.task_features = nn.ModuleList(TaskFeatures(c,False,a) for c,a in zip(in_channels,num_anchors))


class SSDRegressionHead(SSDScoringHead):
    def __init__(self, in_channels: List[int], num_anchors: List[int], bn=True, coder_weights=(10.,10.,5.,5.)):
        bbox_reg = nn.ModuleList()
        for channels, anchors in zip(in_channels, num_anchors):
            bbox_reg.append(nn.Sequential(
                # nn.Dropout2d(p=0.2),
                nn.ConstantPad2d(1, 0.),
                nn.BatchNorm2d(channels) if bn else nn.Identity(channels),
                nn.Conv2d(channels, 4 * anchors, kernel_size=3, bias=False),
            ))
        bbox_reg.apply(init_weights)
        super().__init__(bbox_reg, 4)
        self.task_features = nn.ModuleList(TaskFeatures(c,True,a,coder_weights) for c,a in zip(in_channels,num_anchors))
