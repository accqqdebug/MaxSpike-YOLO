"""GEN1 training-only spectral constraints on the native SSD task features."""
from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Recipe:
    route: str = ""
    window_shape: str = ""
    support_mode: str = ""
    support_power: int = 1
    cutoff_schedule: str = ""
    magnitude_mix: float = 0.
    levels: tuple = (1, 2)  # P3 is index zero in SpikSSD.
    cutoffs: tuple = (0.30, 0.30)
    gain: float = 0.005
    complement: float = 0.05
    hard: bool = False
    coherent: bool = False
    high_ramp: bool = False
    matched_reg: bool = False
    foreground_reg: bool = False


paper = Recipe()
RECIPES = {
    "paper": paper,
    "half_gain": replace(paper, gain=0.0025),
    "no_overlap": replace(paper, complement=0.0),
    "hard_bins": replace(paper, hard=True),
    "motion_support": replace(paper, coherent=True),
    "hard_motion": replace(paper, hard=True, coherent=True),
    "scale_cut": replace(paper, cutoffs=(0.38, 0.22)),
    "scale_motion": replace(paper, cutoffs=(0.38, 0.22), coherent=True),
    "late_high": replace(paper, high_ramp=True),
    "p4_only": replace(paper, levels=(1,), cutoffs=(0.30,)),
    "p5_only": replace(paper, levels=(2,), cutoffs=(0.30,)),
    "balanced_motion": replace(paper, hard=True, coherent=True, high_ramp=True,
                               cutoffs=(0.38, 0.22), gain=0.0025),
    "matched_paper": replace(paper, matched_reg=True),
    "matched_motion": replace(paper, matched_reg=True, coherent=True),
    "matched_hard_motion": replace(paper, matched_reg=True, coherent=True, hard=True),
    "foreground_paper": replace(paper, foreground_reg=True, matched_reg=True),
    "foreground_hard_motion": replace(paper, foreground_reg=True, matched_reg=True, coherent=True, hard=True),
}


def spectrum(x):
    b, c, h, w = x.shape
    return torch.fft.rfft2(x.float().reshape(b, 8, c // 8, h, w).mean(2), norm="ortho")


@torch.no_grad()
def motion_support(events, size):
    # Average within each polarity separately. A stable phase increment survives
    # temporal averaging, including nonzero increments from moving structure.
    b, t, c, h, w = events.shape
    polarity = events.float().reshape(b, t, 2, c // 2, h, w).sum(3)
    pooled = F.adaptive_avg_pool2d(polarity.flatten(0, 1), size).reshape(b, t, 2, *size)
    z = torch.fft.rfft2(pooled.log1p(), norm="ortho")
    cross = z[:, 1:] * z[:, :-1].conj()
    mass = cross.abs().mean(1)
    # A single coincident event pair should not count as persistent motion.
    occupancy = mass.square() / cross.abs().square().mean(1).clamp_min(1e-8)
    coherence = cross.mean(1).abs() / (mass + 0.05 * mass.mean((-2, -1), keepdim=True) + 1e-8)
    return 0.25 + 0.75 * (occupancy * coherence).mean(1, keepdim=True).clamp(0, 1)


def discrepancy(z, ref, mask, hard):
    residual = (z - ref).abs()
    if hard:
        with torch.no_grad():
            masked = residual * mask
            emphasis = masked / masked.amax((-2, -1), keepdim=True).clamp_min(1e-8)
        mask = mask * (0.5 + 0.5 * emphasis)
    total = (mask * (z.abs() + ref.abs())).sum((-2, -1))
    return (mask * residual).sum((-2, -1)) / total.clamp_min(1e-8)


def reduce_matched(parts, features, anchor_counts, matched):
    sizes = [f.shape[-1] * f.shape[-2] * n for f, n in zip(features, anchor_counts)]
    blocks = torch.stack(matched).split(sizes, dim=1)
    terms = []
    for level, low, high in parts:
        positive = (blocks[level] >= 0).any(1).to(high.dtype)
        terms.append(low.mean() + (high * positive).sum() / positive.sum().clamp_min(1))
    return torch.stack(terms).mean()


@torch.no_grad()
def foreground_window(targets, size, image_shape, device):
    h, w = size
    y = (torch.arange(h, device=device) + 0.5) * (image_shape[0] / h)
    x = (torch.arange(w, device=device) + 0.5) * (image_shape[1] / w)
    result = []
    for target in targets:
        boxes = target["boxes"].float()
        if len(boxes) == 0:
            result.append(torch.zeros((h, w), device=device))
            continue
        left, top, right, bottom = boxes.unbind(-1)
        cx, cy = (left + right) * 0.5, (top + bottom) * 0.5
        sx = ((right - left) * 0.55).clamp_min(image_shape[1] / w)
        sy = ((bottom - top) * 0.55).clamp_min(image_shape[0] / h)
        dx = ((x[None, :] - cx[:, None]) / sx[:, None]).square()
        dy = ((y[None, :] - cy[:, None]) / sy[:, None]).square()
        result.append(torch.exp(-0.5 * (dy[:, :, None] + dx[:, None, :])).amax(0))
    return torch.stack(result).unsqueeze(1)


def training_forward(model, events, recipe, progress, targets=None):
    # Capture only the ordinary long-window prediction. Temporary hooks are
    # removed before the multi-view proposal passes or any evaluation.
    captured = {}
    hooks = []
    def record(key):
        def hook(_module, _inputs, result):
            captured.setdefault(key, []).append(result)
        return hook
    try:
        for i in recipe.levels:
            for side in ("classification_head", "regression_head"):
                block = getattr(model.head, side).task_features[i]
                hooks.append(block.register_forward_hook(record((i, side))))
        features, predictions = model(events)
    finally:
        for hook in hooks:
            hook.remove()
    terms = []
    with torch.autocast(device_type=events.device.type, enabled=False):
        for i, cutoff in zip(recipe.levels, recipe.cutoffs):
            if recipe.cutoff_schedule:
                from fcbr_expansion import cutoff_at
                cutoff = cutoff_at(recipe.cutoff_schedule,i,progress)
            shared = features[i].detach()
            ref = spectrum(shared)
            h, w = shared.shape[-2:]
            fy = torch.fft.fftfreq(h, device=shared.device)[:, None]
            fx = torch.fft.rfftfreq(w, device=shared.device)[None, :]
            low = torch.rsqrt(1 + ((fy.square() + fx.square()).sqrt() / (0.25 * cutoff)).pow(8))
            high = 1 - low
            if recipe.coherent:
                high = high * motion_support(events, (h, w))
            if recipe.support_mode:
                reliability = ((motion_support(events,(h,w))-.25)/.75).clamp(0,1)
                if recipe.support_mode == "transient":
                    reliability = 1-reliability
                high = high * (.2+.8*reliability.pow(recipe.support_power))
            reg_values = captured[i, "regression_head"]
            assert len(reg_values) == 1
            window = None
            target_reg = ref
            if recipe.foreground_reg:
                window = foreground_window(targets, (h, w), events.shape[-2:], shared.device)
                if recipe.window_shape == "rim":
                    window = 4*window*(1-window)
                elif recipe.window_shape == "core":
                    window = window.square()
                target_reg = spectrum(shared.float() * window)
            reg = spectrum(reg_values[0] if window is None else reg_values[0].float() * window)
            reg_loss = discrepancy(reg, target_reg, high, recipe.hard)
            if recipe.magnitude_mix:
                amplitude = discrepancy(reg.abs(),target_reg.abs(),high,recipe.hard)
                reg_loss = torch.lerp(reg_loss,amplitude,recipe.magnitude_mix)
            high_weight = (0.25 + 0.75 * progress) if recipe.high_ramp else 1.0
            branches = []
            low_by_class = []
            high_by_class = []
            for value in captured[i, "classification_head"]:
                cls = spectrum(value)
                cls_for_overlap = cls if window is None else spectrum(value.float() * window)
                overlap = F.cosine_similarity((high * cls_for_overlap.abs()).flatten(-2),
                                              (high * reg.abs()).flatten(-2), dim=-1)
                low_loss = discrepancy(cls, ref, low, recipe.hard)
                reg_term = reg_loss
                if recipe.route:
                    from band_routing import band_losses
                    low_loss, reg_term = band_losses(recipe.route, i, cls, reg, ref, low, high, events, (h,w))
                high_loss = high_weight * reg_term + recipe.complement * overlap
                if recipe.matched_reg:
                    low_by_class.append(low_loss.mean(1))
                    high_by_class.append(high_loss.mean(1))
                else:
                    branches.append((low_loss + high_loss).mean())
            if recipe.matched_reg:
                terms.append((i, torch.stack(low_by_class).mean(0), torch.stack(high_by_class).mean(0)))
            else:
                terms.append(torch.stack(branches).mean())
    return features, predictions, (terms if recipe.matched_reg else torch.stack(terms).mean())
