"""A predictive distribution for regression, built without training from the readout of the point prediction.

The point prediction of a row is a weighted mean of the training targets: every view of the table gives one set of weights over the
training rows. The same weights define a distribution over the training targets, and this module turns them into quantiles.

Candidates (each a set of quantiles per row, at the levels 0.001 ... 0.999):
    atoms      the mixture over the views of the weighted training targets;
    sharpT     the same with every view's weights raised to the power T and renormalized (T = 1.5, 2, 3, 5): nearer rows count more;
    vinc       the average over the views of the views' own quantiles;
    resid      the mean of `atoms` plus the weighted distribution of the training rows' held-out residuals;
    blendL     (1 - L) x atoms + L x resid, level by level (L = 0.25, 0.5, 0.75).
Choice: every training row is read once from the other four fifths of the training rows (five reads). The candidate with the lowest CRPS
on these held-out training rows is kept, and its width about the median is scaled by the factor (0.2 ... 2) with the lowest held-out
CRPS. No target of a row to predict is used, and a row's quantiles do not depend on the other rows to predict.
"""
from ._runtime import seeded
import numpy as np
import torch

from . import predict as es

LEVELS = np.linspace(.001, .999, 999)
TAUS, LAMBDAS = (1.5, 2., 3., 5.), (.25, .5, .75)
SCALES = (.2, .3, .4, .5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.35, 1.5, 1.75, 2.)
FOLDS = 5
MAX_ROWS = 10_000          # the held-out reads keep a (rows x rows) weight matrix per view


class _Capture:
    """Records, for the reads of one prediction, every view's weights over the training rows (the readout's label attention)."""

    def __init__(self, queries, context):
        self.queries, self.context, self.views, self._last = queries, context, [], []

    def __enter__(self):
        self._attention, self._validated = es.label_attention, es.regress_validated
        attention, validated, state = self._attention, self._validated, self

        def label_attention(model, support_x, support_y, query_x, label_categorical, chunk, consume=None, trunk_rows=None):
            if not (len(query_x) == state.queries and len(support_y) == state.context):
                return attention(model, support_x, support_y, query_x, label_categorical, chunk, consume=consume, trunk_rows=trunk_rows)
            if consume is None:
                p = attention(model, support_x, support_y, query_x, label_categorical, chunk)
                state._last.append(p.detach().float().cpu().numpy())
                return p
            store = np.zeros((len(query_x), len(support_y)), np.float32)

            def both(p, a, b):
                store[a:b] = p.detach().float().cpu().numpy()
                consume(p, a, b)
            out = attention(model, support_x, support_y, query_x, label_categorical, chunk, consume=both, trunk_rows=trunk_rows)
            state._last.append(store)
            return out

        def regress_validated(model, support_x, query_x, support_y, families=("LL",), chunk=200):
            state._last = []
            out = validated(model, support_x, query_x, support_y, families, chunk=chunk)
            if len(query_x) == state.queries and len(support_y) == state.context:
                if not state._last:
                    raise RuntimeError("tabpoint: no readout weights were seen for this view")
                state.views.append((state._last[-1], int(np.asarray(support_x).shape[1])))
            return out

        es.label_attention, es.regress_validated = label_attention, regress_validated
        return self

    def __exit__(self, *exc):
        es.label_attention, es.regress_validated = self._attention, self._validated
        return False


def _read(estimator, context, y, queries, by_columns=False):
    """The estimator's read of `queries` from (context, y): the point prediction, every view's normalized weights over the context rows
    (float64, on the estimator's device) and the number of columns every view read."""
    from sklearn.base import clone
    reader = clone(estimator)
    if by_columns:      # a wide table whose main read went through column subsets: its held-out reads go the same way
        reader.set_params(column_subsets_below_rows=len(context) + 1)
    reader.fit(context, y)
    seen = 2 if len(queries) == 1 else len(queries)      # the estimator reads a row alone as two copies of it
    with _Capture(seen, len(context)) as capture, torch.no_grad():
        prediction = np.asarray(reader.predict(queries), np.float64)
    if not capture.views:
        raise RuntimeError("tabpoint: the predictive distribution is not available for this table (its rows are read in parts)")
    device = "cuda" if torch.cuda.is_available() and str(getattr(reader, "device", None) or "cuda").startswith("cuda") else "cpu"
    weights = []
    for p, _ in capture.views:
        p = torch.as_tensor(p[:len(queries)], dtype=torch.float64, device=device)
        weights.append(p / p.sum(-1, keepdim=True))
    return prediction, weights, [width for _, width in capture.views]


def _wq(values, weights, levels, rows=512):
    """(K,) values shared by all rows and (n, K) weights -> (n, levels): the left-continuous inverse of every row's weighted empirical
    distribution at the levels."""
    order = values.argsort(stable=True)
    v = values[order]
    out = []
    for lo in range(0, len(weights), rows):
        c = weights[lo:lo + rows][:, order].cumsum(-1)
        c = c / c[:, -1:]
        idx = torch.searchsorted(c, levels.expand(len(c), -1).contiguous(), side="left").clamp_(max=len(v) - 1)
        out.append(v[idx])
    return torch.cat(out)


def _candidates(P, y, r, levels):
    """{name: (n, levels)} for rows with view weights P (a list of (n, K)), training targets y and held-out residuals r."""
    M = sum(P) / len(P)
    out = {"atoms": _wq(y, M, levels)}
    for tau in TAUS:
        S = 0
        for p in P:
            q = p ** tau
            S = S + q / q.sum(-1, keepdim=True)
        out[f"sharp{tau:g}"] = _wq(y, S / len(P), levels)
    out["vinc"] = sum(_wq(y, p, levels) for p in P) / len(P)
    out["resid"] = (M @ y - M @ r)[:, None] + _wq(r, M, levels)
    for lam in LAMBDAS:
        out[f"blend{lam:g}"] = (1 - lam) * out["atoms"] + lam * out["resid"]
    return out


def _crps(q, target, levels):
    u = target[:, None] - q
    return (2 * torch.where(u >= 0, levels * u, (levels - 1) * u)).mean(-1)


def _scaled(q, s):
    m = q[:, q.shape[1] // 2:q.shape[1] // 2 + 1]
    return m + s * (q - m)


def calibrate(estimator, context, y):
    """The held-out part, done once per fitted table: {"residuals", "shape", "scale", "by_columns", "held_out_crps"}."""
    N = len(y)
    if N > MAX_ROWS:
        raise ValueError(f"tabpoint: predict_quantiles handles up to {MAX_ROWS:,} training rows, this table has {N:,}")
    if N < 2 * FOLDS:
        return dict(residuals=np.zeros(N), shape="atoms", scale=1., by_columns=False, held_out_crps={})
    # the main read's column rule decides how the held-out reads go (four fifths of a wide table can fall below the rule's line)
    _, _, widths = _read(estimator, context, y, context.iloc[:min(N, 2)])
    by_columns = context.shape[1] > 500 and all(w == 500 for w in widths)
    fold_of = np.random.default_rng(seeded(43)).permutation(N) % FOLDS
    held_out, P_cv = np.empty(N), None
    for k in range(FOLDS):
        inside = fold_of == k
        rows_in, rows_out = np.flatnonzero(inside), np.flatnonzero(~inside)
        held_out[inside], weights, _ = _read(estimator, context.iloc[rows_out].reset_index(drop=True), y[rows_out],
                                             context.iloc[rows_in].reset_index(drop=True), by_columns=by_columns)
        if P_cv is None:
            P_cv = [torch.zeros((N, N), dtype=torch.float64, device=weights[0].device) for _ in weights]
        a = torch.as_tensor(rows_in, device=weights[0].device)
        b = torch.as_tensor(rows_out, device=weights[0].device)
        for v, w in enumerate(weights[:len(P_cv)]):
            P_cv[v][a[:, None], b[None, :]] = w
    device = P_cv[0].device
    levels = torch.as_tensor(LEVELS, dtype=torch.float64, device=device)
    Y = torch.as_tensor(y, dtype=torch.float64, device=device)
    R = Y - torch.as_tensor(held_out, dtype=torch.float64, device=device)
    with torch.no_grad():
        cv = _candidates(P_cv, Y, R, levels)
        score = {name: float(_crps(q, Y, levels).mean()) for name, q in cv.items()}
        shape = min(score, key=lambda name: score[name])
        by_scale = {s: float(_crps(_scaled(cv[shape], s), Y, levels).mean()) for s in SCALES}
        scale = min(by_scale, key=by_scale.get)
    del P_cv, cv
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dict(residuals=R.cpu().numpy(), shape=shape, scale=float(scale), by_columns=bool(by_columns), held_out_crps=score)


def quantiles(estimator, context, y, queries, calibration, levels=None):
    """(n, levels) quantiles of the rows of `queries`; `levels` None = the 999 levels 0.001 ... 0.999."""
    _, P, _ = _read(estimator, context, y, queries)
    device = P[0].device
    grid = torch.as_tensor(LEVELS, dtype=torch.float64, device=device)
    Y = torch.as_tensor(y, dtype=torch.float64, device=device)
    R = torch.as_tensor(calibration["residuals"], dtype=torch.float64, device=device)
    with torch.no_grad():
        q = _scaled(_candidates(P, Y, R, grid)[calibration["shape"]], calibration["scale"])
    q = np.maximum.accumulate(q.cpu().numpy(), axis=1)
    if levels is None:
        return q
    levels = np.asarray(levels, np.float64).reshape(-1)
    if not ((levels > 0) & (levels < 1)).all():
        raise ValueError("quantile levels must lie strictly between 0 and 1")
    position = np.clip((levels - LEVELS[0]) / (LEVELS[-1] - LEVELS[0]) * (len(LEVELS) - 1), 0, len(LEVELS) - 1)
    lo = np.floor(position).astype(int)
    hi = np.minimum(lo + 1, len(LEVELS) - 1)
    w = position - lo
    return q[:, lo] * (1 - w) + q[:, hi] * w

