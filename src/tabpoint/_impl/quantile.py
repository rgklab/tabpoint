# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import math
import torch

class ColumnQuantiles:

    def __init__(self, context):
        context = context.float()
        finite = torch.isfinite(context)
        self.count = finite.sum(-1)
        self.sorted = torch.where(finite, context, torch.inf).sort(-1).values
        self.empty = self.count < 1

    def transform(self, values):
        values = values.float()
        n = self.count[..., None].clamp_min(1).to(values.dtype)
        x = torch.nan_to_num(values, nan=0.0)
        lo = torch.searchsorted(self.sorted, x, right=False)
        hi = torch.searchsorted(self.sorted, x, right=True)
        last = (self.count[..., None] - 1).clamp_min(0)
        below = self.sorted.gather(-1, (lo - 1).clamp(min=0).minimum(last))
        above = self.sorted.gather(-1, lo.minimum(last))
        span = (above - below).clamp_min(1e-30)
        between = ((x - below) / span).clamp(0, 1)
        inside = (lo > 0) & (lo < self.count[..., None])
        u = torch.where(hi > lo, (lo + hi).to(values.dtype) / 2, torch.where(inside, lo.to(values.dtype) - 0.5 + between, lo.to(values.dtype)))
        u = (u / n).clamp(0.5 / n, 1 - 0.5 / n)
        z = math.sqrt(2.0) * torch.erfinv(2 * u.double() - 1).to(values.dtype)
        z = torch.where(self.empty[..., None], torch.zeros_like(z), z)
        return torch.where(torch.isfinite(values), z, torch.nan)

    def inverse(self, scores):
        scores = scores.float()
        n = self.count[..., None].clamp_min(1).to(scores.dtype)
        u = 0.5 * (1 + torch.erf(torch.nan_to_num(scores, nan=0.0).double() / math.sqrt(2.0))).to(scores.dtype)
        position = (u * n - 0.5).clamp_min(0).minimum(n - 1)
        low = position.floor().long()
        high = (low + 1).minimum((self.count[..., None] - 1).clamp_min(0))
        fraction = position - low.to(scores.dtype)
        a, b = (self.sorted.gather(-1, low), self.sorted.gather(-1, high))
        raw = torch.where(self.empty[..., None], torch.zeros_like(scores), a + fraction * (b - a))
        return torch.where(torch.isfinite(scores), raw, torch.nan)
