# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import math
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint
SIGMA_DATA = 1.0

def edm_coefficients(sigma, sigma_data=SIGMA_DATA):
    total = sigma.square() + sigma_data ** 2
    return (sigma_data ** 2 / total, sigma * sigma_data / total.sqrt(), total.rsqrt(), sigma.log() / 4)

def point_readout(query, support, diagonal, scale, valid, extra_logits=None):
    with torch.autocast(device_type=query.device.type, enabled=False):
        q, s, a = (query.float(), support.float(), diagonal.float())
        centre = s.mean(-2, keepdim=True).detach()
        q, s = (q - centre, s - centre)
        distance = ((q.square() * a).sum(-1, keepdim=True) + a @ s.square().transpose(-1, -2) - 2 * (q * a) @ s.transpose(-1, -2)).clamp_min(0)
        logits = -scale * distance
        if extra_logits is not None:
            logits = logits + extra_logits.float()
        logits = logits.masked_fill(~valid[..., None, :], -torch.inf)
        return (torch.nan_to_num(logits.softmax(-1)), logits)

def support_gaussian(value, sigma, sigma_data=SIGMA_DATA):
    variance = sigma.float().square()
    shrink = sigma_data ** 2 / (sigma_data ** 2 + variance)
    return (value.float() * shrink, variance * shrink)

def value_kernel(query, query_sigma, support_mean, support_variance):
    variance = (query_sigma[..., :, None].float().square() + support_variance[..., None, :].float()).clamp_min(1e-12)
    difference = query[..., :, None].float() - support_mean[..., None, :].float()
    return -difference.square() / (2 * variance) - 0.5 * variance.log()

def mixture_posterior_mean(p, query, query_sigma, support_mean, support_variance):
    qv = query_sigma[..., :, None].float().square()
    sv = support_variance[..., None, :].float()
    total = qv + sv
    own = torch.where(total > 0, sv / total.clamp_min(1e-12), torch.ones_like(total))
    return (p * own).sum(-1) * query.float() + (p * (1 - own) * support_mean.float()[..., None, :]).sum(-1)

class NoiseEmbedding(nn.Module):

    def __init__(self, dim=256, frequencies=32):
        super().__init__()
        self.register_buffer('frequencies', torch.exp(torch.linspace(0.0, math.log(1000.0), frequencies)), persistent=False)
        self.net = nn.Sequential(nn.Linear(4 * frequencies, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, level, noisy):
        angle = level[..., None].float() * self.frequencies
        features = torch.cat((angle.sin(), angle.cos()), -1).flatten(-2)
        return self.net(features) * noisy[..., None]

class TabDiffusion(nn.Module):

    def metric_embedding(self, hidden):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self.metric(hidden.float())

    def forward(self, values, categorical, level, *, sigma=None, noisy_values=None, first_query=0, context_rows=None, recompute=None, columns=None, types=None, stream=None):
        if recompute is None:
            recompute = self.training
        rows = values.shape[1]
        keys = rows if context_rows is None else int(context_rows)
        if not 0 < keys <= rows or (context_rows is not None and first_query < keys):
            raise ValueError('the reconstructed rows come after the context rows')
        corrupted = (level != 0).any(-1)
        edm = self.arm == 'edm' and sigma is not None
        isolate = context_rows is not None and self.support == 'all'
        if isolate and torch.is_grad_enabled():
            raise ValueError('a model trained without a split takes context_rows only for evaluation (no gradient)')
        if types is not None and (edm or not getattr(self, 'value_fourier', 0)):
            raise ValueError('types (categorical feature columns): for a mask-arm model built with value_fourier')
        self.lean_columns, self._lean_sliced = (columns, False)
        tokens, state, phi = self.encode(values, categorical, level, corrupted, sigma > 0 if edm else None, keys, recompute=recompute, isolate=isolate, **{} if types is None else dict(types=types))
        hiddens = self.cell_hidden(tokens, state, phi)
        if columns is not None:
            if not self._lean_sliced:
                hiddens = [hidden[:, :, columns] for hidden in hiddens]
            values, categorical = (values[:, :, columns], categorical[:, columns])
            if edm:
                sigma, noisy_values = (sigma[:, :, columns], noisy_values[:, :, columns])
        numerical = ~categorical[:, :, None]
        cells = values.transpose(1, 2).float()
        if edm:
            cells = torch.where(numerical, noisy_values.transpose(1, 2).float(), cells)
        valid = torch.isfinite(cells)[..., :keys]
        cells = torch.nan_to_num(cells)
        support = cells[..., :keys]
        bandwidth = F.softplus(self.log_bandwidth.float()).clamp_min(0.0001)
        scale = (2 * bandwidth.square() * self.temperature).reciprocal()
        extra = None
        if edm:
            cell_sigma = sigma.transpose(1, 2).float() * numerical
            atom_mean, atom_variance = support_gaussian(support, cell_sigma[..., :keys])
            extra = value_kernel(cells[..., first_query:], cell_sigma[..., first_query:], atom_mean, atom_variance) * numerical[..., None]
        if context_rows is None:
            queries = rows - first_query
            own = torch.arange(queries, device=values.device)
            leave_out = torch.zeros((queries, rows), device=values.device)
            leave_out[own, own + first_query] = -torch.inf
            extra = leave_out if extra is None else extra + leave_out
        if stream is not None:
            if edm or len(hiddens) != 1 or context_rows is None:
                raise ValueError('stream: the mask arm, one hidden view, a clean context (context_rows)')
            rows_per_call, consume = stream
            hidden = hiddens[0]
            embedding = self.metric_embedding(hidden).transpose(1, 2)
            factor = None
            if getattr(self, 'point_logn', None) is not None:
                n = valid.sum(-1).float().clamp_min(2.0)
                factor = (1.0 + self.point_logn.float() * (n.log() - math.log(self.logn))).clamp_min(0.05)
            for a in range(0, rows - first_query, rows_per_call):
                b = min(rows - first_query, a + rows_per_call)
                diagonal = (0.1 * self.query_diagonal(hidden[:, first_query + a:first_query + b]).float()).exp()
                diagonal = (diagonal / diagonal.mean(-1, keepdim=True).clamp_min(1e-08)).transpose(1, 2)
                if factor is not None:
                    diagonal = diagonal * factor[..., None, None]
                consume(point_readout(embedding[:, :, first_query + a:first_query + b], embedding[:, :, :keys], diagonal, scale, valid, extra)[0], a, b)
            return dict(context=support, context_valid=valid, bandwidth=bandwidth)
        views = []
        for hidden in hiddens:
            embedding = self.metric_embedding(hidden).transpose(1, 2)
            diagonal = (0.1 * self.query_diagonal(hidden[:, first_query:]).float()).exp()
            diagonal = (diagonal / diagonal.mean(-1, keepdim=True).clamp_min(1e-08)).transpose(1, 2)
            if getattr(self, 'point_logn', None) is not None:
                n = valid.sum(-1).float().clamp_min(2.0)
                factor = (1.0 + self.point_logn.float() * (n.log() - math.log(self.logn))).clamp_min(0.05)
                diagonal = diagonal * factor[..., None, None]
            views.append(point_readout(embedding[:, :, first_query:], embedding[:, :, :keys], diagonal, scale, valid, extra))
        if len(views) == 1:
            (p, logits), query_hidden = (views[0], hiddens[0][:, first_query:])
        else:
            views = [v[0] for v in views]
            p = torch.stack(views).mean(0)
            with torch.no_grad():
                logits = p.log().masked_fill(~valid[..., None, :], -torch.inf)
            query_hidden = torch.stack(hiddens).mean(0)[:, first_query:]
        if edm:
            mean = mixture_posterior_mean(p, cells[..., first_query:], cell_sigma[..., first_query:], atom_mean, atom_variance)
            mean = torch.where(numerical, mean, (p @ support[..., None]).squeeze(-1)).transpose(1, 2)
        else:
            mean = (p @ support[..., None]).squeeze(-1).transpose(1, 2)
        out = dict(p=p, logits=logits, mean=mean, context=support, context_valid=valid, bandwidth=bandwidth)
        if edm:
            denoised = mean
            if self.residual is not None:
                query_sigma = sigma[:, first_query:].float()
                c_out = edm_coefficients(query_sigma.clamp_min(1e-06))[1]
                correction = self.residual(torch.cat((query_hidden, mean[..., None].to(query_hidden.dtype)), -1))
                denoised = mean + c_out * correction.squeeze(-1).float() * (query_sigma > 0)
            out['denoised'] = denoised
        return out
