import torch
from torch import nn
from torch.nn import functional as F


class HighFrequencyMSF(nn.Module):
    """Predict signed detail on the S4 grid using local and global context."""

    def __init__(self, channels, width=32, heads=4):
        super().__init__()
        self.heads = heads
        self.wide_detail = False
        self.transient = True
        self.context_temperature = True
        self.reduce = nn.Conv2d(channels, width, 1, bias=False)
        self.detail = nn.Conv2d(2 * width, width, 1, bias=False)
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.query = nn.Conv2d(width, width, 1, bias=False)
        self.key = nn.Conv2d(width, width, 1, bias=False)
        self.value = nn.Conv2d(width, width, 1, bias=False)
        self.edge_query = nn.Conv2d(width, width, 1, bias=False)
        self.edge_value = nn.Conv2d(width, width, 1, bias=False)
        nn.init.zeros_(self.edge_query.weight)
        nn.init.zeros_(self.edge_value.weight)
        self.output = nn.Conv2d(width, channels, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def tokens(self, x):
        b, c, h, w = x.shape
        return x.reshape(b, self.heads, c // self.heads, h * w).transpose(-2, -1)

    @staticmethod
    def temporal_lowpass(frames):
        state = frames[0]
        history = [state]
        for frame in frames[1:]:
            state = state + 0.25 * (frame - state)
            history.append(state)
        return torch.stack(history)

    def forward(self, x):
        t, b, _, h, w = x.shape
        z = self.reduce(x.flatten(0, 1))
        smooth = F.avg_pool2d(z, 3, stride=1, padding=1, count_include_pad=False)
        if self.wide_detail:
            wider = F.avg_pool2d(z, 5, 1, 2, count_include_pad=False)
            smooth = .75 * smooth + .25 * wider
        frames = z.reshape(t, b, -1, h, w)
        change = frames - self.temporal_lowpass(frames)
        if self.transient:
            delta = torch.cat((torch.zeros_like(frames[:1]), frames[1:] - frames[:-1]), dim=0)
            change = .8 * change + .2 * delta
        detail = self.detail(torch.cat((z - smooth, change.flatten(0, 1)), dim=1))
        # Keep fine values locally. Pool signed detail and context on matching grids.
        def pool(v):
            return F.avg_pool2d(v, 2, stride=2, ceil_mode=True, count_include_pad=False)

        q = self.tokens(self.query(smooth) + self.edge_query(detail))
        k = self.tokens(self.key(pool(smooth)))
        # Preserve both polarities when compressing sparse event edges.
        peaks = F.max_pool2d(detail.relu(), 2, 2, ceil_mode=True)
        troughs = F.max_pool2d((-detail).relu(), 2, 2, ceil_mode=True)
        v = self.tokens(self.value(peaks - troughs) + self.edge_value(peaks + troughs))
        if self.context_temperature:
            # Reduce attention saturation on event bursts without changing the values.
            q = q * .75
        global_detail = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        global_detail = global_detail.transpose(-2, -1).reshape_as(detail)
        proposal = detail + self.local(detail) + global_detail
        smooth_proposal = F.avg_pool2d(proposal, 3, 1, 1, count_include_pad=False)
        low = self.temporal_lowpass(smooth_proposal.reshape(t, b, -1, h, w))
        correction = self.output(proposal - low.flatten(0, 1))
        # Compress unusually large residuals while preserving small edge responses.
        reference = x.flatten(0, 1).detach().float().square().mean((1,2,3),keepdim=True).clamp_min(1e-6)
        power = correction.detach().float().square().mean((1,2,3),keepdim=True)
        gain = (1 + (power / reference).square()).pow(-0.25)
        return x + (correction * gain.to(correction.dtype)).reshape_as(x)
