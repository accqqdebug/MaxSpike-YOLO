"""Decoupled class ranking and boundary refinement after the fixed GEN1 0065 readout."""
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou

from models.aligned_hypotheses import match_windows
from models.classwise_five import ClasswiseFive
from models.foreground_refinement import paired_iou, shift_score
from models.postfusion_head import projection


BRANCHES = ('car_rank', 'ped_rank', 'car_edges', 'ped_center')
SUBSETS = [subset for size in range(1, 5) for subset in combinations(BRANCHES, size)]
COUPLERS = ('quality', 'foreground', 'competition', 'uncertainty')


def design(number):
    if 70 <= number <= 84:
        return SUBSETS[number - 70], ()
    if 85 <= number <= 88:
        return BRANCHES, (COUPLERS[number - 85],)
    if number == 89:
        return BRANCHES, COUPLERS
    raise ValueError(number)


class WindowTaskHead(nn.Module):
    uses_views = True
    uses_neck = True
    uses_recovery = True

    def __init__(self, number):
        super().__init__()
        self.branches, self.links = design(number)
        self.base = ClasswiseFive(65).requires_grad_(False)
        # Instantiate in the same order for paired, seed-matched initialization.
        self.rank = nn.ModuleList(projection(36, 1) for _ in range(2))
        self.location = nn.ModuleList(projection(24, 2) for _ in range(2))
        self.link = nn.ModuleDict({k: nn.ModuleList(projection(9, 1) for _ in range(2))
                                   for k in COUPLERS})
        for c in range(2):
            self.rank[c].requires_grad_(BRANCHES[c] in self.branches)
            self.location[c].requires_grad_(BRANCHES[c + 2] in self.branches)
        for k, layer in self.link.items():
            layer.requires_grad_(k in self.links)

    @torch.no_grad()
    def encode(self, det, ev, shape):
        frozen = self.base.encode(det, ev, shape)
        base = self.base.read(frozen)
        _, desc, geom = frozen
        b, s, c = (base[key] for key in ('boxes', 'scores', 'labels'))
        wh = (b[:, 2:] - b[:, :2]).clamp_min(1.)
        alternatives, info, valid = match_windows(base, ev[-1])
        # The closest match from each temporal window, with an explicit missingness bit.
        v = valid[:, (0, 2)]
        offset = ((alternatives[:, (0, 2)] - b[:, None]) / wh.repeat(1, 2)[:, None]).clamp(-.28, .28)
        support = info[:, (0, 2), 7:9].flatten(1)
        delta = offset[:, 0] - offset[:, 1]
        uncertainty = delta.abs().mean(1) * v.all(1)
        if len(b):
            overlap = box_iou(b, b)
            peer = overlap.masked_fill(torch.eye(len(b), device=b.device, dtype=torch.bool), 0)
            peer = peer.masked_fill(c[:, None] != c[None, :], 0)
            rival = (peer * s[None]).amax(1)
            other = (overlap.masked_fill(c[:, None] == c[None, :], 0) * s[None]).amax(1)
        else:
            rival, other = s, s
        context = torch.stack((s, rival, other, s-rival, uncertainty), 1)
        spatial = torch.cat((wh.log()/5, v.float(), support, offset.flatten(1), delta,
                             geom[:, 4:8]), 1)
        # Pool channels within each neck view so 128 frames can support the new scorer.
        appearance = desc.reshape(len(b), 16, 16).mean(-1) * 8
        cls = torch.cat((appearance, geom[:, 4:12], wh.log()/5, v.float(), support,
                         context[:, :4]), 1)
        return base, cls, spatial, context, shape

    def read(self, cache):
        base, cls, spatial, ctx, (height, width) = cache
        b, s, cats = (base[k] for k in ('boxes', 'scores', 'labels'))
        boxes, scores = b.clone(), s.clone()
        for c in (0, 1):
            m = cats == c
            if not m.any():
                continue
            xy, conf, feat, loc, context = b[m], s[m], cls[m], spatial[m], ctx[m]
            wh = (xy[:, 2:] - xy[:, :2]).clamp_min(1.)
            has = loc[:, 2:4].amax(1)
            rank = self.rank[c](feat).flatten().tanh() if BRANCHES[c] in self.branches else torch.zeros_like(conf)
            motion = self.location[c](loc).tanh() if BRANCHES[c+2] in self.branches else torch.zeros_like(wh)
            # A vehicle keeps its height. A pedestrian keeps both dimensions near the GEN1 size cutoff.
            shift = motion * (.07 if c == 0 else .09) * (.4 + .6*has[:, None])
            guide = torch.cat((context, has[:, None], rank.detach()[:, None], shift.detach()), 1)
            if 'foreground' in self.links:
                shift = shift * (1 + .7*self.link['foreground'][c](guide).tanh())
            if 'uncertainty' in self.links:
                scale = (1 + .7*self.link['uncertainty'][c](guide).tanh() *
                         (.25 + .75*(context[:, 4:5]*10).clamp(0, 1)))
                shift = shift * scale
                rank = rank * scale.flatten()
            if 'quality' in self.links:
                rank = rank + .65*self.link['quality'][c](guide).flatten().tanh()
            if 'competition' in self.links:
                rank = rank + (context[:, 1]+context[:, 2]).clamp(0, 1) * self.link['competition'][c](guide).flatten().tanh()
            if BRANCHES[c] in self.branches:
                scores[m] = shift_score(conf, rank * (1.15 if c == 1 else .9))
            if BRANCHES[c+2] in self.branches:
                if c == 0:
                    dx = shift*wh[:, 0:1]
                    z = torch.zeros_like(conf)
                    new = xy + torch.stack((dx[:, 0], z, dx[:, 1], z), 1)
                else:
                    new = xy + (shift*wh).repeat(1, 2)
                bound = xy.new_tensor((width, height, width, height))
                boxes[m] = xy + (new.clamp_min(0).minimum(bound) - xy.clamp_min(0).minimum(bound))
        return dict(boxes=boxes, scores=scores, labels=cats)

    def forward(self, det, ev, shape):
        return self.read(self.encode(det, ev, shape))

    def cached_loss(self, batch):
        terms = []
        ranking = [[], []]
        for gt, cache in batch:
            pred = self.read(cache)
            for c in (0, 1):
                m = pred['labels'] == c
                if not m.any():
                    continue
                ref = cache[0]['boxes'][m]
                box = pred['boxes'][m]
                prob = pred['scores'][m].clamp(1.e-6, 1-1.e-6)
                truth = gt['boxes'][gt['labels'] == c]
                target = torch.zeros_like(prob)
                if len(truth):
                    iou = box_iou(ref, truth)
                    best, winner = iou.max(0)
                    ix = winner[best >= .30].unique()
                    if len(ix):
                        match = truth[iou[ix].argmax(1)]
                        fit = paired_iou(box[ix], match)
                        initial = paired_iou(ref[ix], match)
                        if BRANCHES[c+2] in self.branches:
                            terms.append((1-fit + .8*F.relu(initial-fit)).mean())
                        quality = fit.detach() if 'quality' in self.links else initial
                        target[ix] = (.55*(quality >= .50) + .45*quality) * (quality >= .35)
                if BRANCHES[c] in self.branches:
                    ranking[c].append((prob.logit(), target))
        for pairs in ranking:
            if not pairs:
                continue
            logit, target = (torch.cat(items) for items in zip(*pairs))
            pos, bg = target > 0, target == 0
            keep_bg = logit[bg].topk(min(int(bg.sum()), max(4, 2*int(pos.sum())))).values
            if keep_bg.numel():
                terms.append(.2*F.softplus(keep_bg).mean())
            if pos.any():
                terms.append(.4*F.binary_cross_entropy_with_logits(logit[pos], target[pos]))
                if keep_bg.numel():
                    penalty = F.softplus(.3 + keep_bg[None, :] - logit[pos, None]).mean(1)
                    terms.append((penalty * target[pos]).mean())
        zero = next(p for p in self.parameters() if p.requires_grad).reshape(-1)[:0].sum()
        return zero + (torch.stack(terms).mean() if terms else 0.)

    def loss(self, samples, shape):
        return self.cached_loss([(gt, self.encode(d, ev, shape)) for d, gt, ev in samples])
