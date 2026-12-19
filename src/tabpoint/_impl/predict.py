# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import numpy as np
import torch
from .context import TableCodec, decoy_context, decoy_masks, first_evaluation, fits_visible, protocol
from .inputs import clip_sigma, standardize_context
from .quantile import ColumnQuantiles
from . import readout as _readout
DECOYS = dict(fraction=0.0, draws=1, mode='hide')
VIEW = dict(transform='identity', signs=None)
VIEW_TRANSFORMS = ('identity', 'power', 'robust', 'rank')

def yeo_johnson(context, values):
    from scipy import stats
    c, v = (context.detach().cpu().numpy().astype(np.float64), values.detach().cpu().numpy().astype(np.float64))
    out = np.full_like(v, np.nan)
    for j in range(c.shape[1]):
        column, ok = (c[np.isfinite(c[:, j]), j], np.isfinite(v[:, j]))
        if len(column) < 2 or np.ptp(column) == 0:
            out[ok, j] = v[ok, j]
            continue
        try:
            exponent = float(stats.yeojohnson_normmax(column))
        except Exception:
            exponent = 1.0
        fitted = stats.yeojohnson(column, lmbda=exponent)
        mean, scale = (fitted.mean(), fitted.std())
        if not np.isfinite(mean) or not np.isfinite(scale):
            out[ok, j] = v[ok, j]
            continue
        out[ok, j] = (stats.yeojohnson(v[ok, j], lmbda=exponent) - mean) / (scale if scale > 0 else 1.0)
    bound = np.finfo(np.float32).max
    return torch.as_tensor(np.clip(out, -bound, bound), device=values.device)

def member_values(table, categorical, keeps, features):
    if VIEW['transform'] == 'identity':
        x = standardize_context(table, categorical, torch.zeros_like(table, dtype=torch.bool), keeps, clip=features)
    else:
        x = standardize_context(table, categorical, torch.zeros_like(table, dtype=torch.bool), keeps, clip=False)
        fit = torch.isfinite(x) & keeps[..., None]
        columns = features.nonzero().flatten()
        every, context = (x[0][:, columns], torch.where(fit[0][:, columns], x[0][:, columns], torch.nan))
        if VIEW['transform'] == 'power':
            moved = yeo_johnson(context, every)
        elif VIEW['transform'] == 'robust':
            levels = torch.tensor([0.25, 0.5, 0.75], dtype=context.dtype, device=context.device)
            step = max(1, 8000000 // max(1, context.shape[0]))
            low, median, high = torch.cat([torch.nanquantile(context[:, i:i + step], levels, dim=0) for i in range(0, context.shape[1], step)], 1)
            moved = (every - median) / torch.where(low == high, torch.ones_like(high), high - low)
            moved = moved / (1 + (moved / 3.0).square()).sqrt()
        elif VIEW['transform'] == 'rank':
            moved = ColumnQuantiles(context.transpose(0, 1)).transform(every.transpose(0, 1)).transpose(0, 1).to(every.dtype)
        else:
            raise ValueError(VIEW['transform'])
        x = x.clone()
        x[0][:, columns] = moved.to(x.dtype)
        x = torch.where(features[None, None, :], clip_sigma(x, fit), x)
        x = torch.where(categorical[:, None, :], table, x)
    if VIEW['signs'] is not None:
        signs = torch.ones(table.shape[-1], dtype=x.dtype, device=x.device)
        signs[:-1] = torch.as_tensor(np.asarray(VIEW['signs'], np.float64), device=x.device).to(x.dtype)
        x = torch.where(categorical[:, None, :], x, x * signs)
    return x
FEATURE_TYPES = dict(mask=None)
LABEL_ONLY = True
ONEPASS = dict(cells=0)

def onepass_rows(context_rows, columns, chunk):
    trunk = max(chunk, ONEPASS['cells'] // max(1, columns) - context_rows)
    return (trunk, max(1, min(chunk, QUERY_PAIRS // max(1, context_rows))))

@torch.no_grad()
def label_attention(model, support_x, support_y, query_x, label_categorical, chunk, consume=None, trunk_rows=None):
    device = next(model.parameters()).device
    context = torch.as_tensor(np.column_stack([np.asarray(support_x, np.float32), np.asarray(support_y, np.float32)]), device=device)
    categorical = torch.zeros(context.shape[1], dtype=torch.bool, device=device)
    categorical[-1] = bool(label_categorical)
    queries = torch.as_tensor(np.asarray(query_x, np.float32), device=device)
    queries = torch.cat((queries, torch.full((len(queries), 1), torch.nan, device=device)), 1)
    hide = DECOYS['mode'] == 'hide'
    masks = decoy_masks(context[:, -1] if hide else torch.zeros(len(context)), 0.0 if getattr(model, 'support', 'all') == 'context' else DECOYS['fraction'], DECOYS['draws'], bool(label_categorical) and hide).to(device)
    fourier = bool(getattr(model, 'value_fourier', 0))
    types = None
    if fourier:
        raw_context = torch.as_tensor(np.column_stack([np.asarray(support_x, np.float64), np.asarray(support_y, np.float64)]), device=device)
        raw_queries = torch.as_tensor(np.asarray(query_x, np.float64), device=device)
        raw_queries = torch.cat((raw_queries, torch.full((len(raw_queries), 1), torch.nan, dtype=torch.float64, device=device)), 1)
        features = torch.ones(context.shape[1], dtype=torch.bool, device=device)
        features[-1] = False
        if FEATURE_TYPES['mask'] is not None:
            mask = np.asarray(FEATURE_TYPES['mask'], bool)
            if len(mask) != context.shape[1] - 1:
                raise ValueError(f'FEATURE_TYPES: {len(mask)} flags for {context.shape[1] - 1} feature columns')
            types = torch.zeros(1, context.shape[1], dtype=torch.bool, device=device)
            types[0, :-1] = torch.as_tensor(mask, device=device)
    total = 0.0
    for draw in masks:
        given, decoys = decoy_context(context, draw, DECOYS['mode'])
        codec = x_queries = None
        if fourier:
            table = torch.cat((decoy_context(raw_context, draw, DECOYS['mode'])[0], raw_queries))[None]
            keeps = torch.cat((~decoys, torch.zeros(len(raw_queries), dtype=torch.bool, device=device)))[None]
            x = member_values(table, categorical[None], keeps, features)[0].float()
            z_context, x_queries = (x[None, :len(given)], x[len(given):])
        if not fourier:
            codec = TableCodec(given if hide else context, categorical, queries if fits_visible(model) else None)
            z_context = codec.encode(given)[None]
        if consume is not None:
            if len(masks) != 1 or bool(decoys.any()):
                raise ValueError('consume: for a model that predicts without decoy rows (trained in the context layout)')
            for lo in range(0, len(query_x), trunk_rows):
                hi = min(len(query_x), lo + trunk_rows)
                q = torch.as_tensor(np.asarray(query_x[lo:hi], np.float32), device=device)
                known = torch.cat((q, torch.full((len(q), 1), torch.nan, device=device)), 1)

                def take(p, a, b, lo=lo):
                    with torch.autocast(device.type, enabled=False):
                        p = p[0, -1, :, :len(context)].float()
                        consume(p / p.sum(-1, keepdim=True).clamp_min(1e-30), lo + a, lo + b)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    first_evaluation(model, z_context, categorical[None], x_queries[None, lo:hi] if fourier else codec.encode(known)[None], decoys[None], readout=slice(context.shape[1] - 1, context.shape[1]) if LABEL_ONLY else None, stream=(chunk, take), **{} if types is None else dict(types=types))
            return None
        parts = []
        for lo in range(0, len(query_x), chunk):
            q = torch.as_tensor(np.asarray(query_x[lo:lo + chunk], np.float32), device=device)
            known = torch.cat((q, torch.full((len(q), 1), torch.nan, device=device)), 1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                out = first_evaluation(model, z_context, categorical[None], x_queries[None, lo:lo + chunk] if fourier else codec.encode(known)[None], decoys[None], readout=slice(context.shape[1] - 1, context.shape[1]) if LABEL_ONLY else None, **{} if types is None else dict(types=types))
            p = out['p'][0, -1, :, :len(context)].float()
            parts.append(p / p.sum(-1, keepdim=True).clamp_min(1e-30))
        total = total + torch.cat(parts)
    return total / len(masks)
QUERY_PAIRS = 1 << 30

def classify(model, support_x, query_x, labels, num_classes, chunk=16):
    labels = np.asarray(labels).astype(np.int64)
    if ONEPASS['cells'] > 0 and len(query_x):
        trunk, piece = onepass_rows(len(labels), np.asarray(support_x).shape[1] + 1, chunk)
        result, hot = (np.zeros((len(query_x), num_classes), np.float32), {})

        def consume(p, a, b):
            if 'm' not in hot:
                hot['m'] = torch.nn.functional.one_hot(torch.as_tensor(labels), num_classes).float().to(p.device)
            result[a:b] = (p @ hot['m']).cpu().numpy()
        label_attention(model, support_x, labels.astype(np.float32), query_x, True, piece, consume=consume, trunk_rows=trunk)
        return result
    rows = min(16384, max(1, QUERY_PAIRS // max(1, len(labels))))
    block = chunk * max(1, rows // chunk)
    one_hot, out = (None, [])
    for lo in range(0, len(query_x), block):
        p = label_attention(model, support_x, labels.astype(np.float32), query_x[lo:lo + block], True, chunk)
        if one_hot is None:
            one_hot = torch.nn.functional.one_hot(torch.as_tensor(labels), num_classes).float().to(p.device)
        out.append((p @ one_hot).cpu().numpy())
        del p
    return np.concatenate(out) if out else np.zeros((0, num_classes), np.float32)

def regress_validated(model, support_x, query_x, support_y, families=('LL',), chunk=200):
    if model.arm == 'edm' and protocol(model) == 'v2':
        raise ValueError('--readout validated needs the readout weights: not for sampled EDM regression')

    def attention(sx, sy, qx):
        p = label_attention(model, sx, sy, qx, False, chunk)
        return ((p @ torch.as_tensor(np.asarray(sy, np.float32)).to(p.device)).cpu().numpy(), p)
    stream = None
    if ONEPASS['cells'] > 0:

        def stream(sx, sy, qx, consume):
            trunk, piece = onepass_rows(len(sy), np.asarray(sx).shape[1] + 1, chunk)
            label_attention(model, sx, sy, qx, False, piece, consume=consume, trunk_rows=trunk)
    out = _readout.validated(attention, support_x, support_y, query_x, families, stream=stream)
    if not np.isfinite(out['standing']).all():
        raise FloatingPointError('nonfinite regression prediction')
    return out
