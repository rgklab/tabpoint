# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log, seeded
import math
import os
import numpy as np
import torch
_MODEL = {}

def _load(checkpoint_path):
    device = SETTINGS.get('TABPOINT_DEVICE', 'cuda')
    key = (checkpoint_path, device)
    if key not in _MODEL:
        from . import predict as es
        from .loading import load_model
        model, payload = load_model(checkpoint_path, 'ema', device)
        model.eval_layout, model.eval_stats, model.eval_protocol, model.isolation = ('context', 'support', 'v2', 'full')
        es.DECOYS.update(fraction=0.1, draws=1, mode='copy')
        depth = int(SETTINGS.get('POINT_EVAL_DEPTH', '0'))
        if depth:
            model.eval_depth = depth
        _log(f"[tabpoint] loaded {checkpoint_path} on {device}: block applications {depth or 'as trained'}")
        on_gpu = not device.startswith('cpu')
        if SETTINGS.get('POINT_COMPILE', '') == '1' and on_gpu:
            from . import compiled as _compiled
            _compiled.install(model, compiled=True, cudnn_rows=0, eager_from_context=0, min_cells=int(SETTINGS.get('POINT_COMPILE_MIN_CELLS', '150000')))
        fa4_tokens = int(SETTINGS.get('POINT_FA4_TOKENS', '0'))
        from . import trunk as _dual
        if fa4_tokens and on_gpu:
            _dual.fa4_function()
            _dual.AxisAttention.FA4, _dual.AxisAttention.FA4_TOKENS = (True, fa4_tokens)
        else:
            _dual.AxisAttention.FA4 = False
        _MODEL.clear()
        _MODEL[key] = model
    return _MODEL[key]

def ecoc_codebook(k, capacity=10, seed=43, draws=50):
    rest = capacity - 1
    tasks = max(math.ceil(k / rest), 4 * math.ceil(math.log(k, capacity)))
    if SETTINGS.get('POINT_ECOC_TASKS', '') == 'min':
        tasks = min(tasks, math.ceil(k / rest) + 1)
    _log(f"[tabpoint] {k} classes: {tasks} code sub-tasks (POINT_ECOC_TASKS={SETTINGS.get('POINT_ECOC_TASKS', '') or 'unset'})")
    rng = np.random.default_rng(seeded(seed))
    best, best_score = (None, None)
    upper = np.triu_indices(k, 1)
    for _ in range(draws if k <= 200 else 1):
        code, coverage = (np.full((tasks, k), rest, np.int64), np.zeros(k))
        for t in range(tasks):
            chosen = np.argsort(coverage + 0.1 * rng.random(k))[:rest]
            code[t, chosen] = rng.permutation(rest)
            coverage[chosen] += 1
        pair = (code[:, :, None] != code[:, None, :]).sum(0)[upper]
        score = int(pair.min()) * (len(pair) * tasks + 1) + int(pair.sum())
        if best is None or score > best_score:
            best, best_score = (code, score)
    return best

def classify_ecoc(classify, support, query, labels, k, capacity=10):
    code = ecoc_codebook(k, capacity)
    total, count = (np.zeros((len(query), k)), np.zeros(k))
    for row in code:
        p = np.asarray(classify(support, query, row[labels], capacity), np.float64)
        logp = np.log(np.clip(p, 1e-12, None))
        own = row != capacity - 1
        total[:, own] += logp[:, row[own]]
        count[own] += 1
    score = total / count
    score -= score.max(-1, keepdims=True)
    p = np.exp(score)
    return p / p.sum(-1, keepdims=True)

def _plain(frame):
    import pandas as pd
    cols = [c for c in frame.columns if isinstance(frame[c].dtype, pd.StringDtype) or (pd.api.types.is_string_dtype(frame[c].dtype) and (not isinstance(frame[c].dtype, pd.CategoricalDtype)) and (not pd.api.types.is_object_dtype(frame[c].dtype)))]
    return frame.astype({c: object for c in cols}) if cols else frame

def impute_missing(support, query, flags=False, floor=0.01):
    miss_s, miss_q = (np.isnan(support), np.isnan(query))
    with np.errstate(all='ignore'):
        median = np.where(miss_s.all(0), 0.0, np.nanmedian(np.where(miss_s.all(0)[None], 0.0, support), 0))
    s, q = (np.where(miss_s, median, support), np.where(miss_q, median, query))
    if flags:
        cols = miss_s.mean(0) >= floor
        s = np.concatenate([s, miss_s[:, cols].astype(s.dtype)], 1)
        q = np.concatenate([q, miss_q[:, cols].astype(q.dtype)], 1)
    return (s, q)

def relevance(x, target, classification, categorical=None, bins=16, rows=20000, seed=43):
    x, target = (np.asarray(x, np.float64), np.asarray(target))
    if len(x) > rows:
        keep = np.sort(np.random.default_rng(seeded(seed)).choice(len(x), rows, replace=False))
        x, target = (x[keep], target[keep])
    n = len(x)
    if classification:
        t = np.unique(target, return_inverse=True)[1]
    else:
        t = np.searchsorted(np.quantile(np.asarray(target, np.float64), np.linspace(0, 1, 9)[1:-1]), np.asarray(target, np.float64))
    kt = int(t.max()) + 1
    out = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        column = x[:, j]
        missing = ~np.isfinite(column)
        values = column[~missing]
        if len(values) == 0:
            continue
        unique, count = np.unique(values, return_counts=True)
        code = np.full(n, 0, np.int64)
        if len(unique) <= bins:
            code[~missing] = np.searchsorted(unique, values)
            kx = len(unique)
        elif categorical is not None and categorical[j]:
            half = np.random.default_rng(seeded(seed + 1 + j)).random(n) < 0.5
            place = np.searchsorted(unique, values)
            index = np.full(n, -1, np.int64)
            index[~missing] = place
            fit = half & ~missing
            votes = np.bincount(index[fit] * kt + t[fit], minlength=len(unique) * kt).reshape(len(unique), kt)
            label = np.where(votes.sum(1) > 0, votes.argmax(1), kt)
            use = ~half
            code_b = np.where(index[use] >= 0, label[np.maximum(index[use], 0)], kt + 1)
            joint = np.bincount(code_b * kt + t[use], minlength=(kt + 2) * kt).reshape(kt + 2, kt) / max(1, int(use.sum()))
            px, pt = (joint.sum(1, keepdims=True), joint.sum(0, keepdims=True))
            filled = joint > 0
            mi = float((joint[filled] * np.log(joint[filled] / (px @ pt)[filled])).sum())
            out[j] = mi - (int((px > 0).sum()) - 1) * (int((pt > 0).sum()) - 1) / (2.0 * max(1, int(use.sum())))
            continue
        else:
            edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
            code[~missing] = np.searchsorted(edges, values, side='right')
            kx = len(edges) + 1
        if missing.any():
            code[missing] = kx
            kx += 1
        joint = np.bincount(code * kt + t, minlength=kx * kt).reshape(kx, kt) / n
        px, pt = (joint.sum(1, keepdims=True), joint.sum(0, keepdims=True))
        filled = joint > 0
        mi = float((joint[filled] * np.log(joint[filled] / (px @ pt)[filled])).sum())
        out[j] = mi - (int((px > 0).sum()) - 1) * (int((pt > 0).sum()) - 1) / (2.0 * n)
    return out

MORE_ROWS_TABLE = 500000         # more_rows: tables of at most this many training rows read 16,000,000 cells per pass
MORE_ROWS_CELLS = 16000000
MORE_ROWS_CELLS_LONG = 8000000   # longer tables

def _greedy_diverse_pick(order, zc, k, stages=(0.85, 0.92, 0.96, 0.985, 0.996, 1.01)):
    c_n = len(order)
    chosen_mask = np.zeros(c_n, dtype=bool)
    selected = []
    for max_corr in stages:
        if max_corr > 1.0:
            rem = order[~chosen_mask[order]][:k - len(selected)]
            selected.extend(rem.tolist())
            break
        if selected:
            blocked = np.abs(zc[:, selected].T @ zc).max(axis=0) > max_corr
        else:
            blocked = np.zeros(c_n, dtype=bool)
        for j in order:
            jj = int(j)
            if chosen_mask[jj] or blocked[jj]:
                continue
            chosen_mask[jj] = True
            selected.append(jj)
            if len(selected) >= k:
                return np.sort(np.asarray(selected, dtype=np.int64))
            blocked |= np.abs(zc[:, jj] @ zc) > max_corr
    return np.sort(np.asarray(selected[:k], dtype=np.int64))

def _block_passes(n_columns, columns, passes, runs):
    """A table read in blocks of one random order of its columns: the number of passes it takes for the passes that run to read
    every column, and for each pass the block it reads (None for a pass that does not run). `runs(i)` tells whether pass i runs."""
    need = -(-n_columns // columns)
    total = passes
    while sum(1 for i in range(total) if runs(i)) < need and total < passes + 64 * need:
        total += 1
    blocks, done = [], 0
    for i in range(total):
        blocks.append(done if runs(i) else None)
        done += 1 if runs(i) else 0
    return total, blocks


def _mrmr_wide_picks(support, target, classification, mask, columns, passes, seed):
    rng0 = np.random.default_rng(seeded(43))
    if len(support) > 4096:
        r_idx = np.sort(rng0.choice(len(support), 4096, replace=False))
        xs, ys = (np.asarray(support[r_idx], np.float32), np.asarray(target)[r_idx])
    else:
        xs, ys = (np.asarray(support, np.float32), np.asarray(target))
    n_s, c_n = xs.shape
    bad = ~np.isfinite(xs)
    if bad.any():
        all_bad = bad.all(axis=0)
        with np.errstate(all='ignore'):
            med = np.nanmedian(np.where(all_bad[None, :], np.float32(0.0), xs), axis=0).astype(np.float32)
        med = np.where(np.isfinite(med), med, np.float32(0.0))
        xs = np.where(bad, med[None, :], xs)
    xc = xs - xs.mean(axis=0, keepdims=True)
    xstd = xc.std(axis=0, keepdims=True)
    valid_col = xstd.reshape(-1) > 1e-8
    z_raw = xc / np.where(xstd > 1e-8, xstd, np.float32(1.0))
    ranks = np.argsort(np.argsort(xs, axis=0, kind='mergesort'), axis=0, kind='mergesort').astype(np.float32)
    rc = ranks - np.float32(0.5 * (n_s - 1))
    rstd = rc.std(axis=0, keepdims=True)
    z_rank = rc / np.where(rstd > 1e-8, rstd, np.float32(1.0))
    f_raw = np.zeros(c_n, dtype=np.float64)
    f_rnk = np.zeros(c_n, dtype=np.float64)
    G = yn = None
    if classification:
        _, inv, cnts = np.unique(ys, return_inverse=True, return_counts=True)
        k_cls = len(cnts)
        if k_cls > 1 and n_s > k_cls:
            G = np.zeros((n_s, k_cls), dtype=np.float32)
            G[np.arange(n_s), inv] = 1.0
            cnt_col = np.maximum(cnts.astype(np.float32)[:, None], 1.0)
            s_raw = G.T @ z_raw
            r2_raw = np.clip(((s_raw * s_raw) / cnt_col).sum(axis=0) / max(1, n_s), 0.0, 0.9999)
            f_raw = r2_raw / (1.0 - r2_raw) * ((n_s - k_cls) / max(1, k_cls - 1))
            s_rnk = G.T @ z_rank
            r2_rnk = np.clip(((s_rnk * s_rnk) / cnt_col).sum(axis=0) / max(1, n_s), 0.0, 0.9999)
            f_rnk = r2_rnk / (1.0 - r2_rnk) * ((n_s - k_cls) / max(1, k_cls - 1))
    else:
        yf = np.asarray(ys, np.float32)
        yc = yf - yf.mean()
        ystd = float(yc.std())
        if ystd > 1e-12 and n_s > 2:
            yn = yc / ystd
            y_rk = np.argsort(np.argsort(yf, kind='mergesort'), kind='mergesort').astype(np.float32)
            y_rk = (y_rk - np.float32(0.5 * (n_s - 1))) / max(float(y_rk.std()), 1e-8)
            r2_raw = np.clip(((yn @ z_raw) / n_s) ** 2, 0.0, 0.9999)
            r2_rnk = np.clip(((y_rk @ z_rank) / n_s) ** 2, 0.0, 0.9999)
            f_raw = r2_raw / (1.0 - r2_raw) * max(1, n_s - 2)
            f_rnk = r2_rnk / (1.0 - r2_rnk) * max(1, n_s - 2)
    if mask is not None and np.any(mask) and (G is not None or yn is not None):
        for j in np.flatnonzero(mask):
            u, u_inv, u_cnt = np.unique(xs[:, j], return_inverse=True, return_counts=True)
            m_cat = len(u)
            if not 3 <= m_cat <= min(64, max(3, n_s // 2)):
                continue
            if G is not None:
                joint = np.bincount(u_inv * G.shape[1] + inv, minlength=m_cat * G.shape[1]).reshape(m_cat, G.shape[1]).astype(np.float64)
                p_g = np.maximum(cnts.astype(np.float64) / n_s, 1e-12)
                cond = joint / np.maximum(u_cnt[:, None], 1.0)
                r2_cat = float((((cond - p_g[None, :]) ** 2 / (p_g[None, :] * (1.0 - p_g[None, :]).clip(1e-6))) * (u_cnt[:, None] / n_s)).mean(axis=1).sum())
                r2_adj = max(0.0, min(0.9999, (r2_cat - (m_cat - 1) / max(1, n_s - 1))))
            else:
                g_sum = np.bincount(u_inv, weights=yn.astype(np.float64), minlength=m_cat)
                r2_cat = float(((g_sum * g_sum) / np.maximum(u_cnt, 1.0)).sum() / max(1, n_s))
                r2_adj = max(0.0, min(0.9999, (r2_cat - (m_cat - 1) / max(1, n_s - 1)) / max(1e-6, 1.0 - (m_cat - 1) / max(1, n_s - 1))))
            f_cat = r2_adj / (1.0 - r2_adj) * max(1, n_s - 2)
            f_raw[j] = max(f_raw[j], f_cat)
            f_rnk[j] = max(f_rnk[j], f_cat)
    f_raw = np.where(valid_col, np.maximum(f_raw, 0.0), 0.0)
    f_rnk = np.where(valid_col, np.maximum(f_rnk, 0.0), 0.0)
    l_raw = np.log1p(f_raw)
    l_rnk = np.log1p(f_rnk)
    score = 0.5 * (l_raw / max(float(l_raw.max()), 1e-12)) + 0.5 * (l_rnk / max(float(l_rnk.max()), 1e-12))
    if n_s > 512:
        c_rows = np.sort(np.random.default_rng(seeded(47)).choice(n_s, 512, replace=False))
        zc = z_rank[c_rows].copy()
    else:
        zc = z_rank.copy()
    zc = zc - zc.mean(axis=0, keepdims=True)
    znorm = np.linalg.norm(zc, axis=0, keepdims=True)
    zc = (zc / np.where(znorm > 1e-8, znorm, np.float32(1.0))).astype(np.float32)
    n_rel = max(1, passes // 2) if passes > 1 else 1
    picks = []
    blocks = None
    for i in range(passes):
        if i < n_rel:
            if i == 0:
                s_i = np.where(valid_col, score, -10.0)
            else:
                rng_i = np.random.default_rng(seeded([143, *seed, i]))
                s_i = np.where(valid_col, score + rng_i.gumbel(scale=0.25, size=c_n), -10.0)
            order = np.argsort(-s_i, kind='stable')
            picks.append(_greedy_diverse_pick(order, zc, columns))
        else:
            if blocks is None:      # one permutation of the columns, read block by block: no column twice before every column once
                blocks = np.random.default_rng(seeded(43)).permutation(c_n)
            j = i - n_rel
            picks.append(np.sort(np.take(blocks, np.arange(j * columns, (j + 1) * columns), mode='wrap')))
    return picks

@torch.no_grad()
def diffusion_predict(checkpoint_path, train, y, query, task, **options):
    if len(query) == 1:
        import pandas as pd
        both = pd.concat([query, query], ignore_index=True) if isinstance(query, pd.DataFrame) else np.concatenate([np.asarray(query)] * 2)
        return np.asarray(_diffusion_predict_rows(checkpoint_path, train, y, both, task, **options))[:1]
    return _diffusion_predict_rows(checkpoint_path, train, y, query, task, **options)

def _diffusion_predict_rows(checkpoint_path, train, y, query, task, *, n_out=None, cap=60000, chunk=1000, impute='none', drop_missing=1.0, serving='default', keep_empty=0, columns=0, bags=0, cells=0, cell_bags=1, views=1, dup=0.0, recipe='none', counts=50, select=0, onepass=0, more_rows=0, rule_rows=0, _local=True, _rotate=None, _shard=0):
    from . import predict as es
    from . import readout as _readout
    from . import features as _features
    model = _load(checkpoint_path)
    views = int(SETTINGS.get('POINT_VIEWS_REG' if task == 'regression' else 'POINT_VIEWS_CLS', '0')) or views
    es.ONEPASS['cells'] = int(onepass) or int(SETTINGS.get('POINT_ONEPASS_CELLS', '0'))
    if _local and SETTINGS.get('POINT_LOCAL', '') and (len(train) > cap):
        from . import long_tables as _long_tables
        return _long_tables.local_predict(lambda tr, target, qu: diffusion_predict(checkpoint_path, tr, target, qu, task, n_out=n_out, cap=cap, chunk=chunk, impute=impute, drop_missing=drop_missing, serving=serving, keep_empty=keep_empty, columns=columns, bags=bags, cells=cells, cell_bags=cell_bags, views=views, dup=dup, recipe=recipe, counts=counts, select=select, onepass=onepass, more_rows=more_rows, rule_rows=rule_rows, _local=False), train, y, query, task, cap, lambda tr, qu: _features.features(_plain(tr), _plain(qu)), relevance)
    rotate_rows = int(SETTINGS.get('POINT_ROTATE_ROWS', '0'))
    if _rotate is None and rotate_rows > cap and (len(train) > cap):
        from . import long_tables as _long_tables
        same = dict(n_out=n_out, chunk=chunk, impute=impute, drop_missing=drop_missing, serving=serving, keep_empty=keep_empty, columns=columns, bags=bags, cells=cells, cell_bags=cell_bags, views=views, dup=dup, recipe=recipe, counts=counts, select=select, onepass=onepass, more_rows=more_rows, rule_rows=rule_rows, _local=False)
        try:
            return diffusion_predict(checkpoint_path, train, y, query, task, cap=cap, _rotate='probe', **same)
        except _long_tables.RotateTable:
            _log(f'[tabpoint] long-table rule: {len(train):,} training rows > the cap of {cap:,}: the views rotate over disjoint shards of {min(len(train), rotate_rows):,} training rows')
            return diffusion_predict(checkpoint_path, train, y, query, task, cap=rotate_rows, _rotate='on', _shard=cap, **same)
    rows = np.arange(len(train))
    if len(rows) > cap:
        rows = np.sort(np.random.default_rng(seeded(43)).choice(rows, cap, replace=False))
    support, q = _features.features(_plain(train.iloc[rows]), _plain(query))
    if drop_missing < 1.0:
        keep = np.isnan(np.asarray(support, np.float64)).mean(0) <= drop_missing
        if keep.any() and (not keep.all()):
            _log(f'[tabpoint] {int((~keep).sum())} of {len(keep)} feature columns have more than {drop_missing:.0%} of their context cells missing: left out')
            if keep_empty > 0:
                empty = np.flatnonzero(~keep)
                keep[np.random.default_rng(seeded(43)).choice(empty, min(keep_empty, len(empty)), replace=False)] = True
                _log(f'[tabpoint] diagnostic: {min(keep_empty, len(empty))} of those columns kept: {int(keep.sum())} columns')
            support, q = (np.asarray(support)[:, keep], np.asarray(q)[:, keep])
    if columns > 0 and bags <= 0 and (np.asarray(support).shape[1] > columns):
        pick = np.sort(np.random.default_rng(seeded(43)).choice(np.asarray(support).shape[1], columns, replace=False))
        _log(f'[tabpoint] diagnostic: {columns} random columns of {np.asarray(support).shape[1]}')
        support, q = (np.asarray(support)[:, pick], np.asarray(q)[:, pick])
    if impute != 'none':
        support, q = impute_missing(np.asarray(support, np.float64), np.asarray(q, np.float64), flags=impute.endswith('+flag'))
    support, q = (np.asarray(support), np.asarray(q))
    fourier = bool(getattr(model, 'value_fourier', 0))
    mask = noflip = None
    if fourier:
        if impute != 'none' or drop_missing < 1.0 or (columns > 0 and bags <= 0) or (serving != 'default') or (dup > 0):
            raise ValueError('a model built with value_fourier: no impute / drop_missing / column diagnostic / validated serving / dup > 0')
        import pandas as pd
        frame = _plain(train.iloc[rows])
        mask = np.array([isinstance(frame[c].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(frame[c].dtype) for c in frame.columns])
        if len(mask) != support.shape[1]:
            raise RuntimeError(f'{len(mask)} frame columns, {support.shape[1]} feature columns')
        noflip = mask.copy()
        if counts >= 0 and mask.any():
            companions = []
            for c in np.flatnonzero(mask):
                column = np.asarray(support[:, c], np.float64)
                seen = column[np.isfinite(column)]
                values, number = np.unique(seen, return_counts=True)
                if len(values) <= counts:
                    continue
                empty, known = (len(column) - len(seen), dict(zip(values.tolist(), number.tolist())))
                count = lambda part: np.log1p(np.array([known.get(float(v), empty) if np.isfinite(v) else empty for v in np.asarray(part, np.float64)], np.float64))
                companions.append((count(support[:, c]), count(q[:, c])))
            if companions:
                kind = support.dtype
                support = np.concatenate([np.asarray(support, np.float64), np.stack([a for a, _ in companions], 1)], 1).astype(kind)
                q = np.concatenate([np.asarray(q, np.float64), np.stack([b for _, b in companions], 1)], 1).astype(kind)
                mask = np.concatenate([mask, np.zeros(len(companions), bool)])
                noflip = np.concatenate([noflip, np.ones(len(companions), bool)])
                _log(f'[tabpoint] {len(companions)} count column(s) for categorical columns with more than {counts} categories')
        if select and cells > 0 and (support.shape[0] * support.shape[1] > cells) and (support.shape[1] > 32):
            n_rows, n_columns = support.shape
            share = (cells / (n_rows * n_columns)) ** 0.5 if select == 1 else cells / (n_rows * n_columns)
            keep = int(min(n_columns, max(32, round(n_columns * share))))
            if keep < n_columns:
                score = relevance(support, np.asarray(y)[rows], task != 'regression', mask)
                top = np.sort(np.argsort(-score, kind='stable')[:keep])
                _log(f'[tabpoint] select={select}: {keep} of {n_columns} feature columns kept by relevance (mutual information with the target on the context rows: kept {score[top].min():.4f} .. {score[top].max():.4f}, best left out {np.delete(score, top).max():.4f}); rows per pass {min(n_rows, cells // keep)} instead of {max(256, cells // min(n_columns, columns if bags > 0 and columns > 0 else n_columns))}')
                support, q, mask, noflip = (support[:, top], q[:, top], mask[top], noflip[top])
        cat_options = dict(((o.split('=', 1) + ['1'])[:2] for o in SETTINGS.get('POINT_CAT', '').split(',') if o))
        categorical_columns = np.flatnonzero(mask[:len(frame.columns)]) if mask.any() else np.array([], int)
        if cat_options and len(categorical_columns):
            support, q = (np.asarray(support, np.float64).copy(), np.asarray(q, np.float64).copy())
            if cat_options.get('order') == 'freq':
                for c in categorical_columns:
                    seen = support[np.isfinite(support[:, c]), c]
                    values, number = np.unique(seen, return_counts=True)
                    rank = {float(v): float(i) for i, v in enumerate(values[np.argsort(-number, kind='stable')])}
                    for part in (support, q):
                        ok = np.isfinite(part[:, c])
                        part[ok, c] = [rank.get(float(v), float(len(rank))) for v in part[ok, c]]
            if 'onehot' in cat_options:
                most, keep, add_s, add_q = (int(cat_options['onehot']), np.ones(support.shape[1], bool), [], [])
                for c in categorical_columns:
                    values = np.unique(support[np.isfinite(support[:, c]), c])
                    if not 3 <= len(values) <= most:
                        continue
                    keep[c] = False
                    for v in values:
                        add_s.append(np.where(np.isfinite(support[:, c]), (support[:, c] == v).astype(np.float64), np.nan))
                        add_q.append(np.where(np.isfinite(q[:, c]), (q[:, c] == v).astype(np.float64), np.nan))
                if add_s:
                    support = np.concatenate([support[:, keep], np.stack(add_s, 1)], 1)
                    q = np.concatenate([q[:, keep], np.stack(add_q, 1)], 1)
                    mask = np.concatenate([mask[keep], np.zeros(len(add_s), bool)])
                    noflip = np.concatenate([noflip[keep], np.ones(len(add_s), bool)])
                    _log(f'[tabpoint] POINT_CAT onehot: {int((~keep).sum())} categorical columns -> {len(add_s)} indicator columns; {support.shape[1]} feature columns')
            if 'notype' in cat_options:
                mask = np.zeros_like(mask)
            support, q = (support.astype(np.float32), q.astype(np.float32))
            _log(f'[tabpoint] POINT_CAT {cat_options}: {int(mask.sum())} columns named categorical, {support.shape[1]} feature columns')
        cat_perm = 'perm' in cat_options
        es.FEATURE_TYPES['mask'] = mask
        _log(f'[tabpoint] real-value model: {int(mask.sum())} categorical of {len(mask)} feature columns, recipe {recipe}, views {views}')
    select_mode = SETTINGS.get('POINT_SELECT', 'own')
    if select_mode not in ('own', 'none'):
        raise ValueError('POINT_SELECT: unset | none')
    if select_mode == 'none' and dup == -1:
        dup = 0.0

    def regress(sx, target, qx):
        result = es.regress_validated(model, sx, qx, target, () if select_mode == 'none' else _readout.OFFICIAL_FAMILIES, chunk=chunk)
        readouts = result.get('readouts') or {}
        used = _readout.OFFICIAL if _readout.OFFICIAL in readouts else list(readouts)[-1] if readouts else None
        if used is not None:
            r = readouts[used]
            _log(f"[tabpoint] readout: rows={len(target)} queries={len(qx)} setting={r['setting']!r} z={float(r['z']):.3f} held_out={float(r['held_out']):.6g} held_out_mean={float(r['held_out_standing']):.6g} taken={bool(float(r['z']) > _readout.Z and r['setting'] != _readout.STANDING)} reused={bool(result.get('reused', False))}")
        return np.asarray(result['standing'] if used is None else readouts[used]['significant'], np.float64)
    classes = 0 if task == 'regression' else int(np.asarray(y, np.int64)[rows].max()) + 1
    seed = [int(support.shape[0]), int(support.shape[1])]

    def one_view(predict, sx, target, qx, view, classification):
        if view == 0:
            return np.asarray(predict(sx, target, qx), np.float64)
        signs = np.random.default_rng(seeded([43, *seed, view])).choice(np.array([-1.0, 1.0], np.float32), sx.shape[1]).astype(sx.dtype)
        a, b = (sx * signs, qx * signs)
        if classification:
            order = np.random.default_rng(seeded([47, *seed, view])).permutation(classes)
            p = np.clip(np.asarray(predict(a, order[np.asarray(target)], b), np.float64)[:, order], 1e-12, None)
            return p / p.sum(-1, keepdims=True)
        flip = -1.0 if view % 2 else 1.0
        return flip * np.asarray(predict(a, flip * np.asarray(target, np.float64), b), np.float64)

    def chosen_views(predict, target, classification, support, q):
        n_views = max(1, views)
        target = np.asarray(target)
        wide_mode = SETTINGS.get('POINT_WIDE_MODE', 'hyb_mrmr')
        column_cells = int(SETTINGS.get('POINT_COLUMN_CELLS', '0')) or cells
        column_rows = int(SETTINGS.get('POINT_COLUMN_ROWS', '0'))
        legacy_reading = column_rows > 0      # column_subsets_below_rows: the reading of version 0.5.0
        many_columns = False
        if wide_mode == 'v050' or legacy_reading:
            column_rule = bags > 0 and columns > 0 and (support.shape[1] > columns) and (cells <= 0 or support.shape[0] * support.shape[1] > column_cells or support.shape[0] < column_rows)
        else:
            # far more columns than training rows: column subsets whatever the size, four of them chosen on the training rows, and
            # the reading of sparse columns. Every other table keeps the rule of 0.5.0 (random subsets above the cell budget).
            many_columns = columns > 0 and support.shape[1] > columns and support.shape[1] >= float(SETTINGS.get('POINT_COLUMN_RATIO', '20')) * support.shape[0]
            column_rule = bags > 0 and columns > 0 and (support.shape[1] > columns) and (cells <= 0 or support.shape[0] * support.shape[1] > column_cells or many_columns)
        if _rotate == 'probe' and (not column_rule):
            from . import long_tables as _long_tables
            raise _long_tables.RotateTable()
        if _rotate == 'on':
            column_rule = False
        width = columns if column_rule else support.shape[1]
        # more_rows (version 0.4.0): a table that one pass can not hold is read with more rows per pass. The rule looks at the size of
        # the table alone. `budget`, `n_bags`, `n_cell_bags` are the cell budget and the subset counts of this call; without the
        # option, and whenever a pass already reads the whole context or a whole shard, they are the released ones.
        budget, n_bags, n_cell_bags, kept = (cells, bags, cell_bags, None)
        if more_rows and cells > 0:
            most = min(len(support), _shard) if _rotate == 'on' and _shard else len(support)      # the rows a pass can read at all

            def reads(c):
                return min(most, max(256, c // width))
            if reads(MORE_ROWS_CELLS) > reads(cells):
                if (int(rule_rows) or len(support)) <= MORE_ROWS_TABLE:
                    # up to 500,000 training rows: 16,000,000 cells per pass, and of the released passes those whose view applies the
                    # identity or the power transform (4 of 8)
                    budget = MORE_ROWS_CELLS
                    kept = {'identity', 'power'}
                elif not column_rule and 2 * reads(MORE_ROWS_CELLS_LONG) >= 3 * reads(cells):
                    # longer tables: 8,000,000 cells per pass and 4 passes, which keeps the time of the released reading. Only where a
                    # pass then reads at least 1.5 times the rows: a pass that is already near the 100,000-row cap stays as it is
                    budget, n_bags, n_cell_bags, n_views = (MORE_ROWS_CELLS_LONG, 4, 4, min(n_views, 4))
        subsets = [None]
        shards = None
        if _rotate == 'on':
            from . import long_tables as _long_tables
            shards = _long_tables.Shards(len(support), width, budget, size=_shard, merge='rotate')
            shards = shards if shards.active() else None
        elif SETTINGS.get('POINT_SHARD_ROWS', '') and (not column_rule):
            from . import long_tables as _long_tables
            shards = _long_tables.Shards(len(support), width, budget)
            shards = shards if shards.active() else None
        if shards is None and budget > 0 and (support.shape[0] * width > budget):
            part = max(256, budget // width)
            count = max(1, n_bags if column_rule else n_cell_bags)
            order = np.random.default_rng(seeded(47)).permutation(len(support))
            subsets = [np.sort(order[b * part:(b + 1) * part] if (b + 1) * part <= len(order) else np.random.default_rng(seeded(47 + b)).choice(len(support), min(part, len(support)), replace=False)) for b in range(count)]
        passes = max(n_views, len(subsets), n_bags if column_rule else 1)
        if column_rule and many_columns and wide_mode == 'hyb_mrmr':
            # half of the passes are chosen on the training rows, half are random blocks: enough of them to read every column
            passes = max(passes, 2 * max(4, -(-support.shape[1] // columns)))
        cover = blocks = None
        if column_rule and (not many_columns) and (not legacy_reading) and wide_mode == 'hyb_mrmr' and support.shape[1] > 4 * columns:
            # the cell rule on a table with more than 2,000 columns: every pass that runs reads one block of a permutation of the
            # columns, and the table gets as many passes as it takes to read every column (8 up to 4,000 columns)
            cover = np.random.default_rng(seeded(43)).permutation(support.shape[1])
            passes, blocks = _block_passes(support.shape[1], columns, passes, lambda i: kept is None or recipe != 'transforms' or es.VIEW_TRANSFORMS[i % n_views % len(es.VIEW_TRANSFORMS)] in kept)
        if passes > 1 or column_rule:
            _log(f'[tabpoint] {passes} passes: {n_views} views' + (f', column rule {columns} of {support.shape[1]}' if column_rule else '') + (f', {len(subsets)} row subset(s) of {len(subsets[0])}' if subsets[0] is not None else ''))
        if budget != cells:
            read = len(shards.parts[0]) if shards is not None else len(subsets[0]) if subsets[0] is not None else len(support)
            run = sum(1 for i in range(passes) if kept is None or recipe != 'transforms' or es.VIEW_TRANSFORMS[i % n_views % len(es.VIEW_TRANSFORMS)] in kept)
            _log(f'[tabpoint] more rows per pass: {read:,} rows a pass, {budget:,} cells per pass (released reading: {cells:,} cells); {run} of the {passes} passes are run')
        wide_picks = None
        if column_rule and wide_mode == 'hyb_mrmr' and many_columns:
            wide_picks = _mrmr_wide_picks(support, target, classification, mask, columns, passes, seed)
        sparse_rows = float(SETTINGS.get('POINT_SPARSE_ROWS', '400'))
        sparse_active = (not legacy_reading) and (many_columns or len(support) < sparse_rows)
        outs = []
        try:
            for i in range(passes):
                view = i % n_views
                if kept is not None and recipe == 'transforms' and es.VIEW_TRANSFORMS[view % len(es.VIEW_TRANSFORMS)] not in kept:
                    continue      # more_rows: a pass keeps what its index gives it (view, column subset, row subset or shard)
                if column_rule:
                    pick = wide_picks[i] if wide_picks is not None else np.sort(np.take(cover, np.arange(blocks[i] * columns, (blocks[i] + 1) * columns), mode='wrap')) if cover is not None else np.sort(np.random.default_rng(seeded(43 + i)).choice(support.shape[1], columns, replace=False))
                else:
                    pick = None
                part_rows = subsets[i % len(subsets)]
                sx, tg, qx = (support, target, q)
                if part_rows is not None:
                    sx, tg = (sx[part_rows], tg[part_rows])
                if pick is not None:
                    sx, qx = (sx[:, pick], qx[:, pick])
                signs = np.random.default_rng(seeded([43, *seed, view])).choice(np.array([-1.0, 1.0]), support.shape[1])
                signs[noflip] = 1.0
                if fourier and cat_perm and (view > 0) and (mask is not None) and mask.any():
                    sx, qx = (np.array(sx, np.float64), np.array(qx, np.float64))
                    here = mask if pick is None else mask[pick]
                    for c in np.flatnonzero(here):
                        # the codes of the WHOLE context column (it holds every code a row to predict can carry): a row subset of the
                        # context plus the rows of one batch would make the order depend on which rows are predicted together
                        column = c if pick is None else pick[c]
                        values = np.unique(support[np.isfinite(support[:, column]), column])
                        if not len(values):
                            continue
                        moved = np.random.default_rng(seeded([53, *seed, view, int(c)])).permutation(len(values)).astype(np.float64)
                        for part in (sx, qx):
                            ok = np.isfinite(part[:, c])
                            at = np.minimum(np.searchsorted(values, part[ok, c]), len(values) - 1)
                            part[ok, c] = np.where(values[at] == part[ok, c], moved[at], np.nan)      # a code the context lacks: missing
                    sx, qx = (sx.astype(support.dtype), qx.astype(support.dtype))
                es.FEATURE_TYPES['mask'] = mask if pick is None else mask[pick]
                es.VIEW.update(transform=es.VIEW_TRANSFORMS[view % len(es.VIEW_TRANSFORMS)] if recipe == 'transforms' else 'identity', signs=None if view == 0 else signs if pick is None else signs[pick], sparse=sparse_active)
                if classification:
                    order_c = np.arange(classes) if view == 0 else np.random.default_rng(seeded([47, *seed, view])).permutation(classes)
                    if shards is not None:
                        p = shards.read(lambda part: np.asarray(predict(sx[part], order_c[tg[part]], qx), np.float64)[:, order_c], len(qx), view, True)
                    else:
                        p = np.asarray(predict(sx, order_c[tg], qx), np.float64)[:, order_c]
                    p = np.clip(p, 1e-12, None)
                    p = p / p.sum(-1, keepdims=True)
                    outs.append(np.log(p) if recipe == 'transforms' else p)
                else:
                    flip = -1.0 if view % 2 else 1.0
                    if shards is not None:
                        outs.append(flip * shards.read(lambda part: np.asarray(predict(sx[part], flip * np.asarray(tg[part], np.float64), qx), np.float64), len(qx), view, False))
                    else:
                        outs.append(flip * np.asarray(predict(sx, flip * np.asarray(tg, np.float64), qx), np.float64))
        finally:
            es.VIEW.update(transform='identity', signs=None, sparse=True)
            es.FEATURE_TYPES['mask'] = mask
        stack = np.stack(outs)
        if classification:
            mean = stack.mean(0)
            if recipe == 'transforms':
                mean = np.exp(mean - mean.max(-1, keepdims=True))
                mean = mean / mean.sum(-1, keepdims=True)
            return mean
        cut = int(0.2 * len(stack)) if recipe == 'transforms' else 0
        if cut > 0:
            stack = np.sort(stack, 0)[cut:len(stack) - cut]
        return stack.mean(0)

    def chosen(predict, target, classification, support=support, q=q):
        if fourier:
            return chosen_views(predict, target, classification, support, q)
        if _rotate == 'probe':
            _log('[tabpoint] long-table rule: not implemented for a model without value_fourier - this table is read as before')
        if bags > 0 and columns > 0 and (support.shape[1] > columns) and (cells <= 0 or support.shape[0] * support.shape[1] > cells):
            keep = len(support)
            if cells > 0 and len(support) * columns > cells:
                keep = max(256, cells // columns)
            _log(f'[tabpoint] column rule: {bags} subsets of {columns} columns of {support.shape[1]}' + (f', {keep} of {len(support)} rows each' if keep < len(support) else ''))
            total = 0.0
            for b in range(bags):
                pick = np.sort(np.random.default_rng(seeded(43 + b)).choice(support.shape[1], columns, replace=False))
                if keep < len(support):
                    rows_b = np.sort(np.random.default_rng(seeded(47 + b)).choice(len(support), keep, replace=False))
                    total = total + np.asarray(predict(support[rows_b][:, pick], np.asarray(target)[rows_b], q[:, pick]), np.float64)
                else:
                    total = total + np.asarray(predict(support[:, pick], target, q[:, pick]), np.float64)
            return total / bags
        subsets = [None]
        if cells > 0 and support.shape[0] * support.shape[1] > cells:
            part = max(256, cells // support.shape[1])
            count = max(1, cell_bags)
            order = np.random.default_rng(seeded(47)).permutation(len(support))
            _log(f'[tabpoint] context {support.shape[0]} x {support.shape[1]} = {support.shape[0] * support.shape[1]:,} cells above {cells:,}: {count} subset(s) of {part} rows')
            subsets = [np.sort(order[b * part:(b + 1) * part] if (b + 1) * part <= len(order) else np.random.default_rng(seeded(47 + b)).choice(len(support), min(part, len(support)), replace=False)) for b in range(count)]
        if len(subsets) > 1 or views > 1:
            passes = max(max(1, views), len(subsets))
            if views > 1:
                _log(f'[tabpoint] {views} views: {passes} passes')
            total = 0.0
            for i in range(passes):
                pick = subsets[i % len(subsets)]
                sx, tg = (support, target) if pick is None else (support[pick], np.asarray(target)[pick])
                total = total + one_view(predict, sx, tg, q, i % max(1, views), classification)
            return total / passes
        if serving != 'validated':
            return predict(support, target, q)
        raise RuntimeError('this option (serving) is not part of the public release')
        report = {}
        name, keep, bag_rows = validated.choose(predict, support, target, classification, report=report)
        _log(f'[tabpoint] serving: {report}')
        return validated.serve(predict, support, target, q, keep, bag_rows, classification)
    if task == 'regression':
        pred = chosen(regress, np.asarray(y, np.float64)[rows], False)
        if not np.isfinite(pred).all():
            raise FloatingPointError('nonfinite regression prediction')
        if dup > 0:
            raise RuntimeError('this option (exact_match) is not part of the public release')
            train_key, query_key = _exact.duplicate_keys(_plain(train), _plain(query))
            pred, hit = _exact.duplicate_blend(train_key, query_key, np.asarray(y, np.float64), pred, dup)
            _log(f'[tabpoint] exact-match memory (weight {dup:g}): {int(hit.sum())} of {len(hit)} query rows repeat a training row')
        elif dup == -2:
            raise RuntimeError('this option (exact_match) is not part of the public release')
            context_key, query_key = _exact.duplicate_keys(_plain(train).iloc[rows], _plain(query))
            pred, hit = _exact.duplicate_blend(context_key, query_key, np.asarray(y, np.float64)[rows], pred, 0.0)
            _log(f"[tabpoint] exact-match rule ON (decided on the benchmark's validation folds): {int(hit.sum())} of {len(hit)} query rows repeat a context row")
        elif dup < 0:
            raise RuntimeError('this option (exact_match) is not part of the public release')
            context_key, query_key = _exact.duplicate_keys(_plain(train).iloc[rows], _plain(query))
            target = np.asarray(y, np.float64)[rows]
            before = pred
            pred, twin_report = _exact.twin_rule(lambda sx, tg, qx: chosen(regress, tg, False, sx, qx), context_key, query_key, support, target, pred)
            twin_report['query_rows_changed'] = int((np.asarray(pred) != np.asarray(before)).sum())
            _log(f'[tabpoint] validated exact-match rule: {twin_report}')
        return pred
    labels = np.asarray(y, np.int64)[rows]
    k = int(labels.max()) + 1
    classify = lambda sx, qx, lab, classes: es.classify(model, sx, qx, lab, classes, chunk=chunk)
    p = np.asarray(chosen(lambda sx, lab, qx: classify_ecoc(classify, sx, qx, lab, k) if k > 10 else classify(sx, qx, lab, k), labels, True), np.float64)
    if not np.isfinite(p).all():
        raise FloatingPointError('nonfinite probabilities')
    out = np.zeros((len(q), max(k, int(n_out or 0))))
    out[:, :k] = p
    out = np.clip(out, 1e-08, 1.0)
    out = out / out.sum(-1, keepdims=True)
    if dup > 0:
        raise RuntimeError('this option (exact_match) is not part of the public release')
        train_key, query_key = _exact.duplicate_keys(_plain(train), _plain(query))
        codes = np.asarray(y, np.int64)
        codes = np.where(codes < out.shape[1], codes, -1)
        out, hit = _exact.duplicate_blend(train_key, query_key, codes, out, dup, classes=out.shape[1])
        out = np.clip(out, 1e-08, 1.0)
        out = out / out.sum(-1, keepdims=True)
        _log(f'[tabpoint] exact-match memory (weight {dup:g}): {int(hit.sum())} of {len(hit)} query rows repeat a training row')
    elif dup == -2:
        raise RuntimeError('this option (exact_match) is not part of the public release')
        context_key, query_key = _exact.duplicate_keys(_plain(train).iloc[rows], _plain(query))
        out, hit = _exact.duplicate_blend(context_key, query_key, labels, out, 1.0, classes=out.shape[1])
        _log(f"[tabpoint] exact-match rule ON (decided on the benchmark's validation folds): {int(hit.sum())} of {len(hit)} query rows repeat a context row")
    elif dup < 0:
        raise RuntimeError('this option (exact_match) is not part of the public release')
        context_key, query_key = _exact.duplicate_keys(_plain(train).iloc[rows], _plain(query))
        width = out.shape[1]

        def held_out(sx, lab, qx):
            part = np.asarray(chosen(lambda a, b, c: classify_ecoc(classify, a, c, b, k) if k > 10 else classify(a, c, b, k), lab, True, sx, qx), np.float64)
            full = np.zeros((len(qx), width))
            full[:, :k] = part
            full = np.clip(full, 1e-08, 1.0)
            return full / full.sum(-1, keepdims=True)
        before = out
        out, twin_report = _exact.twin_rule_classes(held_out, context_key, query_key, support, labels, out, width)
        twin_report['query_rows_changed'] = int((np.abs(out - before).max(-1) > 0).sum())
        _log(f'[tabpoint] validated exact-match rule: {twin_report}')
    return out
