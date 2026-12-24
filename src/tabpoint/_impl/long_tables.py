# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log, seeded
import os
import numpy as np
import torch
RECORD = dict(open=None, calls=None)

def install():
    from . import model as dm
    from . import predict as es
    if getattr(dm.point_readout, '_records_mass', False):
        return
    readout, attention = (dm.point_readout, es.label_attention)

    def point_readout(query, support, diagonal, scale, valid, extra_logits=None):
        p, logits = readout(query, support, diagonal, scale, valid, extra_logits)
        if RECORD['open'] is not None:
            RECORD['open'].append(torch.logsumexp(logits[0, -1].float(), -1).cpu())
        return (p, logits)

    def label_attention(model, support_x, support_y, query_x, *args, **kwargs):
        outer, RECORD['open'] = (RECORD['open'], [])
        try:
            return attention(model, support_x, support_y, query_x, *args, **kwargs)
        finally:
            pieces, RECORD['open'] = (RECORD['open'], outer)
            if RECORD['calls'] is not None and pieces:
                RECORD['calls'].append(torch.cat(pieces).numpy().astype(np.float64))
    point_readout._records_mass = True
    dm.point_readout, es.label_attention = (point_readout, label_attention)
    _log('[long_read] the kernel mass of the pointing read-out is recorded per test row')

def with_mass(predict, queries):
    outer, RECORD['calls'] = (RECORD['calls'], [])
    try:
        out = predict()
    finally:
        calls, RECORD['calls'] = (RECORD['calls'], outer)
    masses = [c for c in calls if len(c) == queries]
    if not masses:
        raise RuntimeError(f'long_read: no label-attention call for {queries} query rows (calls of {[len(c) for c in calls]} rows): the shard merge needs POINT_ONEPASS_CELLS (one call for all test rows)')
    return (out, np.mean(masses, 0))

class RotateTable(Exception):
    pass

class Shards:

    def __init__(self, rows, width, cells, size=None, merge=None):
        self.size = int(SETTINGS.get('POINT_SHARD_ROWS', '0')) if size is None else int(size)
        merge, _, t = (SETTINGS.get('POINT_SHARD_MERGE', 'mass') if merge is None else merge).partition(':')
        self.merge, self.t = (merge, float(t or 1.0))
        if self.merge not in ('mass', 'mean', 'rotate'):
            raise ValueError(f'POINT_SHARD_MERGE={self.merge}')
        self.parts = None
        if self.size > 0:
            size = self.size if cells <= 0 else min(self.size, max(256, cells // max(1, width)))
            if rows > size:
                count = -(-rows // size)
                order = np.random.default_rng(seeded(47)).permutation(rows)
                self.parts = [np.sort(part) for part in np.array_split(order, count)]
                if self.merge != 'rotate':
                    install()
                _log(f'[long_read] shards: {rows:,} context rows in {count} shards of {len(self.parts[0]):,} rows, merge {self.merge}' + (f' (T = {self.t:g})' if self.merge == 'mass' else ''))

    def active(self):
        return self.parts is not None

    def read(self, predict, queries, view, classification):
        if self.merge == 'rotate':
            out = np.asarray(predict(self.parts[view % len(self.parts)]), np.float64)
            if classification:
                out = np.clip(out, 1e-12, None)
                out = out / out.sum(-1, keepdims=True)
            return out
        outs, masses = ([], [])
        for rows in self.parts:
            out, mass = with_mass(lambda rows=rows: predict(rows), queries)
            out = np.asarray(out, np.float64)
            if classification:
                out = np.clip(out, 1e-12, None)
                out = out / out.sum(-1, keepdims=True)
            outs.append(out)
            masses.append(mass)
        masses = np.stack(masses)
        if self.merge == 'mean':
            weights = np.full_like(masses, 1.0 / len(masses))
        else:
            z = (masses - masses.max(0, keepdims=True)) / self.t
            weights = np.exp(z)
            weights = weights / weights.sum(0, keepdims=True)
        top = weights.max(0)
        _log(f'[long_read] view {view}: log-sum-exp per shard (mean over the test rows) {np.round(masses.mean(1), 3).tolist()}; the largest shard weight of a test row: median {np.median(top):.3f}, 90% {np.quantile(top, 0.9):.3f} (equal weights = {1 / len(masses):.3f})')
        stack = np.stack(outs)
        return (stack * (weights[..., None] if stack.ndim == 3 else weights)).sum(0)

def _kmeans(x, groups, seed=43, rounds=25):
    rng = np.random.default_rng(seeded(seed))
    centres = x[rng.choice(len(x), groups, replace=False)].copy()
    for _ in range(rounds):
        d = (x * x).sum(1, keepdims=True) - 2 * x @ centres.T + (centres * centres).sum(1)
        nearest = d.argmin(1)
        for g in range(groups):
            members = x[nearest == g]
            centres[g] = members.mean(0) if len(members) else x[rng.integers(len(x))]
    return centres

def local_predict(call, train, y, query, task, cap, features, relevance):
    option = SETTINGS.get('POINT_LOCAL', '')
    groups, _, share = option.partition(':')
    groups, share = (int(groups), float(share or 0.5))
    y = np.asarray(y)
    support, q = features(train, query)
    x, z = (np.asarray(support, np.float64), np.asarray(q, np.float64))
    mean = np.nanmean(x, 0)
    std = np.nanstd(x, 0)
    mean, std = (np.where(np.isfinite(mean), mean, 0.0), np.where(np.isfinite(std) & (std > 0), std, 1.0))
    score = np.asarray(relevance(support, y, task != 'regression'), np.float64)
    weight = np.sqrt(np.clip(score, 0, None) / score.max()) if np.isfinite(score).all() and score.max() > 0 else np.ones(x.shape[1])
    x = np.clip(np.nan_to_num((x - mean) / std), -5, 5) * weight
    z = np.clip(np.nan_to_num((z - mean) / std), -5, 5) * weight
    sample = z if len(z) <= 50000 else z[np.random.default_rng(seeded(43)).choice(len(z), 50000, replace=False)]
    groups = max(1, min(groups, len(sample)))
    centres = _kmeans(sample, groups)
    nearest = np.concatenate([((z[a:a + 100000] ** 2).sum(1, keepdims=True) - 2 * z[a:a + 100000] @ centres.T + (centres ** 2).sum(1)).argmin(1) for a in range(0, len(z), 100000)]) if len(z) else np.zeros(0, int)
    near_rows = int(round(share * cap))
    _log(f'[long_read] local contexts: {len(z):,} test rows in {groups} groups (sizes {np.bincount(nearest, minlength=groups).tolist()}); each context = {near_rows:,} nearest + {cap - near_rows:,} random of {len(x):,} training rows; feature weights {np.round(weight, 2).tolist()[:40]}')
    out = None
    for g in range(groups):
        members = np.flatnonzero(nearest == g)
        if not len(members):
            continue
        d = ((x - centres[g]) ** 2).sum(1)
        near = np.argpartition(d, near_rows - 1)[:near_rows] if near_rows > 0 else np.zeros(0, int)
        taken = np.zeros(len(x), bool)
        taken[near] = True
        rest = np.flatnonzero(~taken)
        extra = np.random.default_rng(seeded([43, g])).choice(rest, min(cap - near_rows, len(rest)), replace=False)
        rows = np.sort(np.concatenate([near, extra]))
        radius = float(np.sqrt(d[near].max())) if len(near) else 0.0
        inside = float((((z[members] - centres[g]) ** 2).sum(1) <= radius ** 2).mean())
        _log(f"[long_read] group {g}: {len(members):,} test rows, context {len(rows):,} rows (radius of the near rows {radius:.3f}; {inside:.1%} of the group's test rows inside it)")
        part = np.asarray(call(train.iloc[rows].reset_index(drop=True), y[rows], query.iloc[members].reset_index(drop=True)))
        if out is None:
            out = np.zeros((len(z), *part.shape[1:]), part.dtype)
        out[members] = part
    return out
