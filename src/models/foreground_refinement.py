"""Class-specific foreground verification and independent edge refinement on GEN1."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import box_iou
from models.postfusion_head import ProposalHead, projection


def shift_score(score, residual):
    change = residual.expm1()
    return score + score * (1 - score) * change / (1 + score * change)


def paired_iou(boxes, targets):
    inter = (torch.minimum(boxes[:, 2:], targets[:, 2:]) -
             torch.maximum(boxes[:, :2], targets[:, :2])).clamp_min(0).prod(1)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    truth_area = (targets[:, 2:] - targets[:, :2]).prod(1)
    return inter / (area + truth_area - inter).clamp_min(1e-6)


class ForegroundRefinement(nn.Module):
    def __init__(self, number):
        super().__init__()
        self.parent = ProposalHead(45).requires_grad_(False)
        self.foreground = nn.ModuleList(projection(32, 1) for _ in range(2))
        self.refine = number == 48
        if self.refine:
            self.foreground.requires_grad_(False)
            self.edges = nn.ModuleList(projection(14, 4) for _ in range(2))
            self.gain = nn.ModuleList(projection(18, 1) for _ in range(2))

    def predict(self, det, evidence, shape):
        with torch.no_grad():
            parent = self.parent(det, evidence, shape)
        boxes, scores, labels = (parent[k] for k in ('boxes', 'scores', 'labels'))
        maps, size = evidence
        core = maps[:, :, 1:4, 1:4]
        mean = core.mean((-2,-1))
        # Spatial event distribution and temporal activity are distinct cues.
        contrast = (core - mean[:,:,None,None]) / (1 + mean.abs()[:,:,None,None])
        visual = torch.cat((contrast.flatten(1), mean, size), 1)
        borders = torch.stack((maps[:,:,:,0].mean(-1), maps[:,:,:,-1].mean(-1),
                               maps[:,:,0,:].mean(-1), maps[:,:,-1,:].mean(-1)), -1)
        border_feat = torch.cat((size, (borders - mean[:,:,None]).flatten(1)), 1)
        out_scores, out_boxes = scores.clone(), boxes.clone()
        predicted_gain = scores.new_zeros(scores.shape)
        for c, verifier in enumerate(self.foreground):
            sel = labels == c
            residual = .65 * verifier(visual[sel]).flatten().tanh()
            if self.refine:
                original = boxes[sel]
                extent = (original[:,2:] - original[:,:2]).clamp_min(1.).repeat(1,2)
                offsets = .055 * self.edges[c](border_feat[sel]).tanh()
                frame = original.new_tensor([shape[1], shape[0], shape[1], shape[0]])
                corrected = torch.maximum(torch.minimum(original + extent*offsets,
                                           torch.maximum(original, frame)), original.clamp(max=0))
                out_boxes[sel] = corrected
                signal = torch.cat((border_feat[sel], offsets.detach()), 1)
                gain = self.gain[c](signal).flatten().tanh()
                predicted_gain[sel] = gain
                residual = residual + .25 * gain.detach()
            out_scores[sel] = shift_score(scores[sel], residual)
        return dict(boxes=out_boxes, scores=out_scores, labels=labels), boxes, predicted_gain

    def forward(self, det, evidence, shape):
        return self.predict(det, evidence, shape)[0]

    def loss(self, samples, shape):
        terms = []
        buckets = [([], []) for _ in range(2)]
        for det, gt, evidence in samples:
            pred, original, gains = self.predict(det, evidence, shape)
            for c in range(2):
                sel = pred['labels'] == c
                if not sel.any():
                    continue
                boxes = original[sel]
                truth = gt['boxes'][gt['labels'] == c]
                quality = boxes.new_zeros(len(boxes))
                positive = torch.empty(0, dtype=torch.long, device=boxes.device)
                if len(truth):
                    ious = box_iou(boxes, truth.float())
                    quality, owner = ious.max(1)
                    best, indices = ious.max(0)
                    positive = indices[best >= .5].unique()
                if self.refine:
                    keep = quality >= .35
                    if keep.any():
                        fitted = pred['boxes'][sel][keep]
                        target = truth[owner[keep]]
                        after = paired_iou(fitted, target)
                        norm = (boxes[keep,2:] - boxes[keep,:2]).clamp_min(1.).repeat(1,2)
                        edge_loss = F.smooth_l1_loss((fitted-target)/norm,
                                                    torch.zeros_like(fitted), beta=.04)
                        delta = ((after.detach()-quality[keep])/.10).clamp(-1,1)
                        gain_loss = F.smooth_l1_loss(gains[sel][keep], delta, beta=.15)
                        terms.append(edge_loss + .5*(1-after).mean() + .25*gain_loss)
                else:
                    logit = pred['scores'][sel].clamp(1e-5, 1-1e-5).logit()
                    buckets[c][0].append(logit[positive])
                    buckets[c][1].append(logit[quality<.1])
        for pos, neg in buckets:
            if not neg:
                continue
            pos, neg = torch.cat(pos), torch.cat(neg)
            if len(neg):
                hard = neg.topk(min(len(neg),max(4,2*len(pos)))).values
                terms.append(F.softplus(hard).mean())
            if len(pos):
                terms.append(F.softplus(-pos).mean())
        zero = next(p for p in self.parameters() if p.requires_grad).flatten()[:0].sum()
        return zero + (torch.stack(terms).mean() if terms else 0.)
