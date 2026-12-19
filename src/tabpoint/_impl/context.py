# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import torch
from .model import edm_coefficients
from .constants import SIGMA_MAX, T_MIN
from .quantile import ColumnQuantiles

def clean_context_rows(model, given):
    return given if model.support == 'context' or getattr(model, 'eval_layout', 'trained') == 'context' else None

def protocol(model):
    return getattr(model, 'eval_protocol', 'v2')

def row_noise_level(model, c_noise, noised):
    c_noise = torch.as_tensor(c_noise, device=noised.device, dtype=torch.float32)
    if protocol(model) == 'v1':
        return c_noise.expand(noised.shape[:2])
    return torch.where(noised.any(-1), c_noise, torch.zeros_like(c_noise))

def decoy_masks(labels, fraction, draws, categorical, seed=0):
    labels = torch.as_tensor(labels).float().cpu()
    masks = torch.zeros((draws, len(labels)), dtype=torch.bool)
    labelled = torch.isfinite(labels).nonzero().flatten()
    count = min(int(round(fraction * len(labelled))), len(labelled) - 2)
    if count <= 0:
        return masks
    generator = torch.Generator().manual_seed(seed)
    order = labelled[torch.randperm(len(labelled), generator=generator)]
    for k in range(draws):
        masks[k, order[(k * count + torch.arange(count)) % len(order)]] = True
        if categorical:
            for c in labels[labelled].unique():
                rows = order[labels[order] == c]
                if masks[k, rows].all():
                    masks[k, rows[0]] = False
    return masks

def decoy_context(context, decoys, mode='hide'):
    if mode == 'copy':
        extra = context[decoys].clone()
        extra[:, -1] = torch.nan
        return (torch.cat((context, extra)), torch.cat((torch.zeros_like(decoys), torch.ones(len(extra), dtype=torch.bool, device=decoys.device))))
    if mode != 'hide':
        raise ValueError(mode)
    given = context.clone()
    given[decoys, -1] = torch.nan
    return (given, decoys)

@torch.no_grad()
def first_evaluation(model, context, categorical, known, decoys=None, readout=None, types=None, stream=None):
    known = known.float()
    open_cells = torch.isnan(known)
    is_cat = categorical[:, None, :].expand_as(known)
    given, columns = (context.shape[1], known.shape[-1])
    level = known.new_zeros((len(known), given + known.shape[1], 2))
    layout = dict(first_query=given, context_rows=clean_context_rows(model, given), recompute=False)
    if readout is not None:
        layout['columns'] = readout
    if decoys is not None and decoys.any():
        if model.arm != 'mask':
            raise NotImplementedError('decoy rows: mask arm only')
        level[:, :given, 1] = decoys.to(level.device, level.dtype) * max(1.0 / columns, T_MIN)
    if model.arm == 'mask':
        level[:, given:, 1] = (open_cells.sum(-1).float() / columns).clamp_min(T_MIN)
        if getattr(model, 'value_fourier', 0):
            level[:, given:, 1] = max(1.0 / columns, T_MIN)
        if types is not None:
            layout['types'] = types
        if stream is not None:
            layout['stream'] = stream
        return model(torch.cat((context, known), 1), categorical, level, **layout)
    sigma = torch.tensor(SIGMA_MAX, device=known.device)
    noised = open_cells & ~is_cat
    c_in, c_noise = edm_coefficients(sigma)[2:]
    x = torch.where(noised, torch.zeros_like(known), torch.nan_to_num(known))
    level[:, given:, 0] = row_noise_level(model, c_noise, noised)
    level[:, given:, 1] = ((open_cells & is_cat).sum(-1).float() / categorical.sum(-1).clamp_min(1)[:, None].float()).clamp_min(T_MIN)
    values = torch.where(is_cat, known, torch.where(noised, c_in * x, x))
    return model(torch.cat((context, values), 1), categorical, level, sigma=torch.cat((torch.zeros_like(context), sigma * noised), 1), noisy_values=torch.cat((context, x), 1), **layout)

class TableCodec:

    def __init__(self, context, categorical, extra=None):
        self.categorical = torch.as_tensor(categorical, dtype=torch.bool, device=context.device)
        fit = context if extra is None else torch.cat((context, extra.to(context.device, context.dtype)))
        self.quantiles = ColumnQuantiles(fit.transpose(0, 1))

    def encode(self, raw):
        z = self.quantiles.transform(raw.transpose(0, 1)).transpose(0, 1)
        return torch.where(self.categorical[None], raw.float(), z)

    def decode(self, values):
        raw = self.quantiles.inverse(values.transpose(0, 1)).transpose(0, 1)
        return torch.where(self.categorical[None], values.round(), raw)

def fits_visible(model):
    return getattr(model, 'stats', 'all') == 'visible' and getattr(model, 'eval_stats', 'given') == 'given'
