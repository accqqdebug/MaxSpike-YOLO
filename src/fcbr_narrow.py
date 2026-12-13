"""Training-only FCBR for the pedestrian readout of GEN1 candidate 0124."""
import torch
from torch.nn import functional as F


def narrow_mask(height, width, device):
    fy = torch.fft.fftfreq(height, device=device)[:, None]
    fx = torch.fft.rfftfreq(width, device=device)[None, :]
    radius = (fx.square() + fy.square()).sqrt()
    return torch.rsqrt(1 + (radius / 0.045).pow(8))


@torch.no_grad()
def frequency_targets(planes):
    # planes: proposal, early/late, polarity, height, width
    early, late = planes.float().unbind(dim=1)
    a, b = (torch.fft.rfft2(v, norm="ortho") for v in (early, late))
    energy = a.abs() * b.abs()
    support = ((a * b.conj()).real.clamp_min(0) /
               (energy + 0.05 * energy.mean((-2, -1), keepdim=True) + 1e-8))
    support = support.clamp(0, 1).mean(1, keepdim=True)
    shared = ((a + b) * 0.5).mean(1, keepdim=True)
    size = early.shape[-2:]
    low = narrow_mask(*size, early.device)
    image = torch.fft.irfft2(shared * low, s=size, norm="ortho")
    edge = torch.fft.irfft2(shared * (1 - low) * support, s=size, norm="ortho").abs()

    def density(x):
        pooled = F.adaptive_avg_pool2d(x[:, :, 4:19, 4:19], 6).flatten(1)
        return ((pooled - pooled.mean(1, keepdim=True)) /
                (0.25 + pooled.std(1, keepdim=True))).clamp(-2, 2)

    return density(image), density(edge), image, edge, low


def readout_spectrum(layer, image):
    kernel = layer[0].weight[:, :36].reshape(1, 24, 6, 6)
    kernel = F.interpolate(kernel, size=image.shape[-2:], mode="bilinear", align_corners=False)
    grouped = (kernel * image).reshape(len(image), 8, 3, *image.shape[-2:]).mean(2)
    return torch.fft.rfft2(grouped, norm="ortho")


def spectral_error(output, target, band):
    magnitude = (band * (output.abs() + target.abs())).sum((-2, -1))
    return (band * (output - target).abs()).sum((-2, -1)) / magnitude.clamp_min(1e-8)


def readout_fcbr(student, teacher, proposals, features, iou, planes, shape):
    if planes is None:
        return student.geometry[1][0].weight.sum() * 0
    low_hint, high_hint, image, edge, low = frequency_targets(planes)
    use = proposals["labels"] == 1
    boxes = {key: val[use] for key, val in proposals.items()}
    den = features[0][use]
    geo = features[-1][use]

    def predict(model, density):
        return model.read(boxes, (density, None, None, None, None, geo), shape)

    pred = predict(student, den)
    with torch.no_grad():
        cls_target = predict(teacher, den + 0.35 * low_hint)
        reg_target = predict(teacher, den + 0.35 * high_hint)

    def logits(out):
        return torch.logit(out["scores"].clamp(1e-5, 1 - 1e-5))

    q = iou[use]
    conf = (q >= 0.50) | (q < 0.20)
    good = q >= 0.35
    span = (boxes["boxes"][:, 2:] - boxes["boxes"][:, :2]).clamp_min(1).repeat(1, 2)
    cls = F.smooth_l1_loss(logits(pred), logits(cls_target), reduction="none", beta=0.15)
    delta = (pred["boxes"] - reg_target["boxes"]) / span
    geom = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none", beta=0.02).mean(1)
    hints = ((cls * conf).sum() / conf.sum().clamp_min(1)
             + (geom * good).sum() / good.sum().clamp_min(1))

    return hints + response_penalty(student, image, edge, low)


def response_penalty(student, image, edge, low):
    high = 1 - low
    cls_z = 0.5 * (readout_spectrum(student.foreground[1], image)
                   + readout_spectrum(student.quality[1], image))
    reg_z = readout_spectrum(student.geometry[1], edge)
    cls_ref = torch.fft.rfft2(image, norm="ortho")
    reg_ref = torch.fft.rfft2(edge, norm="ortho")
    overlap = F.cosine_similarity((high * cls_z.abs()).flatten(-2),
                                  (high * reg_z.abs()).flatten(-2), dim=-1, eps=1e-8)
    return 0.25 * (spectral_error(cls_z, cls_ref, low)
                           + spectral_error(reg_z, reg_ref, high) + 0.05 * overlap).mean()


def annotated_fcbr(student, planes):
    _, _, image, edge, low = frequency_targets(planes)
    return response_penalty(student, image, edge, low)
