"""Class-specific quality supervision for the GEN1 SSD outputs."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou, clip_boxes_to_image


class ClassQuality(nn.Module):
    def __init__(self, channels, anchors, categories):
        super().__init__()
        self.categories = tuple(categories)
        self.readout = nn.Conv2d(channels, anchors*len(categories), 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, features):
        fixed = features.detach()
        local = F.avg_pool2d(fixed, 3, 1, 1, count_include_pad=False)
        raw = self.readout(fixed-local).tanh()
        batch, _, h, w = raw.shape
        selected = raw.reshape(batch,-1,len(self.categories),h,w).permute(0,3,4,1,2).flatten(1,3)
        zero = torch.zeros_like(selected[...,0])
        return torch.stack([selected[...,self.categories.index(c)] if c in self.categories else zero
                            for c in (0,1)],dim=-1)


def quality_loss(outputs, anchors, targets, matches, categories, objective, coder, shape):
    base = outputs["cls_logits"].detach().float()
    shift = outputs["class_quality_shift"].float()
    by_category = []
    for category in categories:
        positive, negative = [], []
        boxes = outputs["ped_bbox_regression"] if category==1 and "ped_bbox_regression" in outputs else outputs["bbox_regression"]
        for n,(anchor,gt,match) in enumerate(zip(anchors,targets,matches)):
            with torch.no_grad():
                fg = torch.where(match>=0)[0]
                fg = fg[gt["labels"][match[fg]]==category]
                top = base[n,:,category].topk(min(64,len(anchor))).indices
                ids = torch.cat((fg,top)).unique()
                pred = coder.decode_single(boxes[n,ids].detach().float(),anchor[ids].float())
                truth = gt["boxes"][gt["labels"]==category].float()
                q = (box_iou(clip_boxes_to_image(pred,shape),truth).amax(1)
                     if len(truth) else pred.new_zeros(len(ids)))
                if objective=="thresholds":
                    target = ((q>=.50).float()+(q>=.75).float())*.5
                else:
                    target = q
            loss = F.binary_cross_entropy_with_logits(base[n,ids,category]+shift[n,ids,category],
                                                      target,reduction="none")
            pos = q>=.50
            if pos.any():positive.append(loss[pos])
            if (~pos).any():negative.append(loss[~pos])
        if positive:
            terms=[torch.cat(positive).mean()]
            if negative:terms.append(torch.cat(negative).mean())
            by_category.append(torch.stack(terms).mean())
        elif negative:
            by_category.append(.1*torch.cat(negative).mean())
    return torch.stack(by_category).mean() if by_category else shift.reshape(-1)[:0].sum()
