# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import torch
STANDARD_CLIP = 100.0

def standardize_context(raw, categorical, hidden, context, min_rows=2, clip=False):
    values = raw.double()
    rows = context[..., None] | (context.sum(-1) < min_rows)[:, None, None]
    fit = torch.isfinite(values) & ~hidden & rows
    count = fit.sum(1, keepdim=True).clamp_min(1)
    mean = torch.where(fit, values, 0.0).sum(1, keepdim=True) / count
    variance = torch.where(fit, values - mean, 0.0).square().sum(1, keepdim=True) / count
    scaled = ((values - mean) / (variance.sqrt() + 1e-06)).clamp(-STANDARD_CLIP, STANDARD_CLIP)
    if clip is not False:
        clipped = clip_sigma(scaled, fit)
        scaled = clipped if clip is True else torch.where(torch.as_tensor(clip, device=scaled.device)[None, None, :], clipped, scaled)
    return torch.where(categorical[:, None, :], raw, scaled.to(raw.dtype))

def clip_sigma(values, fit, threshold=4.0):

    def moments(mask):
        count = mask.sum(1, keepdim=True)
        mean = torch.where(mask, values, 0.0).sum(1, keepdim=True) / count.clamp_min(1)
        variance = torch.where(mask, values - mean, 0.0).square().sum(1, keepdim=True) / (count - 1).clamp_min(1)
        return (count, mean, variance.sqrt().clamp_min(1e-06))
    _, mean, std = moments(fit)
    keep = fit & (values >= mean - threshold * std) & (values <= mean + threshold * std)
    count, kept_mean, kept_std = moments(keep)
    mean, std = (torch.where(count > 0, kept_mean, mean), torch.where(count > 0, kept_std, std))
    reach = values.abs().log1p()
    return torch.minimum(torch.maximum(values, mean - threshold * std - reach), mean + threshold * std + reach)
