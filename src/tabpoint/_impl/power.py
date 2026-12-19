# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import math
import torch
_SQRT_EPS = math.sqrt(2.2e-16)
_GOLDEN = 0.5 * (3.0 - math.sqrt(5.0))
_XTOL = 1.48e-08
_MAX_EVALUATIONS = 500
_CELLS_PER_BLOCK = 20000000

def _transform(log1p_abs, positive, exponent):
    eps = torch.finfo(log1p_abs.dtype).eps
    exponent = exponent[None, :]
    zero = exponent.abs() < eps
    for_positive = torch.where(zero, log1p_abs, torch.expm1(exponent * log1p_abs) / torch.where(zero, torch.ones_like(exponent), exponent))
    two = ~((exponent - 2).abs() > eps)
    for_negative = torch.where(two, -log1p_abs, -torch.expm1((2 - exponent) * log1p_abs) / torch.where(two, torch.ones_like(exponent), 2 - exponent))
    return torch.where(positive, for_positive, for_negative)

def _negative_log_likelihood(exponent, log1p_abs, positive, valid, count, signed_log_sum):
    y = torch.where(valid, _transform(log1p_abs, positive, exponent), 0.0)
    mean = y.sum(0) / count
    variance = torch.where(valid, y - mean, 0.0).square().sum(0) / count
    log_variance = torch.where(variance >= torch.finfo(y.dtype).tiny, variance.log(), -torch.inf)
    value = -count / 2 * log_variance + (exponent - 1) * signed_log_sum
    return -torch.where(torch.isinf(value), -torch.inf, value)

def _bounds(x, valid):
    kind = torch.finfo(x.dtype)
    largest = torch.where(valid, x.abs(), 0.0).amax(0)
    scale = torch.log1p(20 * largest)
    log_eps = math.log(kind.eps)
    lower = (math.log(kind.tiny) - log_eps) / 2 / scale
    upper = (math.log(kind.max) + log_eps) / 2 / scale
    negative = (x < 0) & valid
    every, some = ((negative | ~valid).all(0), negative.any(0))
    low = torch.where(every, 2 - upper, torch.where(some, torch.maximum(2 - upper, lower), lower))
    high = torch.where(every, 2 - lower, torch.where(some, torch.minimum(2 - lower, upper), upper))
    return (low, high)

def _sign(t):
    return torch.sign(t) + (t == 0).to(t.dtype)

def _exponents(x, valid):
    count = valid.sum(0).to(x.dtype)
    log1p_abs, positive = (torch.log1p(x.abs()), x >= 0)
    signed_log_sum = torch.where(valid, torch.sign(x) * log1p_abs, 0.0).sum(0)
    a, b = _bounds(x, valid)
    usable = torch.isfinite(a) & torch.isfinite(b) & (a <= b)

    def objective(points, columns):
        return _negative_log_likelihood(points, log1p_abs[:, columns], positive[:, columns], valid[:, columns], count[columns], signed_log_sum[columns])
    every = torch.arange(x.shape[1], device=x.device)
    fulc = a + _GOLDEN * (b - a)
    nfc, xf = (fulc.clone(), fulc.clone())
    rat, e = (torch.zeros_like(a), torch.zeros_like(a))
    fx = objective(xf, every)
    ffulc, fnfc = (fx.clone(), fx.clone())
    xm = 0.5 * (a + b)
    tol1 = _SQRT_EPS * xf.abs() + _XTOL / 3.0
    tol2 = 2.0 * tol1
    for _ in range(_MAX_EVALUATIONS - 1):
        active = usable & ((xf - xm).abs() > tol2 - 0.5 * (b - a))
        if not active.any():
            break
        parabola = e.abs() > tol1
        r = (xf - nfc) * (fx - ffulc)
        q = (xf - fulc) * (fx - fnfc)
        p = (xf - fulc) * q - (xf - nfc) * r
        q = 2.0 * (q - r)
        p = torch.where(q > 0.0, -p, p)
        q = q.abs()
        accepted = parabola & (p.abs() < (0.5 * q * e).abs()) & (p > q * (a - xf)) & (p < q * (b - xf))
        step = p / q
        at_edge = (xf + step - a < tol2) | (b - (xf + step) < tol2)
        step = torch.where(at_edge, tol1 * _sign(xm - xf), step)
        golden_e = torch.where(xf >= xm, a - xf, b - xf)
        new_e = torch.where(accepted, rat, golden_e)
        new_rat = torch.where(accepted, step, _GOLDEN * golden_e)
        x_new = xf + _sign(new_rat) * torch.maximum(new_rat.abs(), tol1)
        columns = active.nonzero().flatten()
        fu = torch.full_like(fx, torch.inf)
        fu[columns] = objective(x_new[columns], columns)
        better = fu <= fx
        right = x_new >= xf
        new_a = torch.where(better, torch.where(right, xf, a), torch.where(x_new < xf, x_new, a))
        new_b = torch.where(better, torch.where(right, b, xf), torch.where(x_new < xf, b, x_new))
        second = ~better & ((fu <= fnfc) | (nfc == xf))
        third = ~better & ~second & ((fu <= ffulc) | (fulc == xf) | (fulc == nfc))
        new_fulc = torch.where(better | second, nfc, torch.where(third, x_new, fulc))
        new_ffulc = torch.where(better | second, fnfc, torch.where(third, fu, ffulc))
        new_nfc = torch.where(better, xf, torch.where(second, x_new, nfc))
        new_fnfc = torch.where(better, fx, torch.where(second, fu, fnfc))
        new_xf = torch.where(better, x_new, xf)
        new_fx = torch.where(better, fu, fx)
        a, b = (torch.where(active, new_a, a), torch.where(active, new_b, b))
        fulc, ffulc = (torch.where(active, new_fulc, fulc), torch.where(active, new_ffulc, ffulc))
        nfc, fnfc = (torch.where(active, new_nfc, nfc), torch.where(active, new_fnfc, fnfc))
        xf, fx = (torch.where(active, new_xf, xf), torch.where(active, new_fx, fx))
        e, rat = (torch.where(active, new_e, e), torch.where(active, new_rat, rat))
        xm = 0.5 * (a + b)
        tol1 = _SQRT_EPS * xf.abs() + _XTOL / 3.0
        tol2 = 2.0 * tol1
    all_zero = (torch.where(valid, x, 0.0) == 0).all(0)
    return torch.where(all_zero, torch.ones_like(xf), torch.where(usable, xf, torch.ones_like(xf)))

def yeo_johnson(context, values):
    c, v = (context.detach().to(torch.float64), values.detach().to(torch.float64))
    out = torch.where(torch.isfinite(v), v, torch.nan)
    width = max(1, _CELLS_PER_BLOCK // max(1, c.shape[0]))
    for start in range(0, c.shape[1], width):
        x, rows = (c[:, start:start + width], v[:, start:start + width])
        valid = torch.isfinite(x)
        count = valid.sum(0)
        top = torch.where(valid, x, -torch.inf).amax(0)
        bottom = torch.where(valid, x, torch.inf).amin(0)
        between = (valid & (x != top) & (x != bottom)).any(0)
        fit = (count >= 2) & (top != bottom) & between
        if not fit.any():
            continue
        columns = fit.nonzero().flatten()
        x, rows, valid = (x[:, columns], rows[:, columns], valid[:, columns])
        x = torch.where(valid, x, 0.0)
        exponent = _exponents(x, valid)
        fitted = torch.where(valid, _transform(torch.log1p(x.abs()), x >= 0, exponent), 0.0)
        count = valid.sum(0).to(x.dtype)
        mean = fitted.sum(0) / count
        scale = (torch.where(valid, fitted - mean, 0.0).square().sum(0) / count).sqrt()
        good = torch.isfinite(mean) & torch.isfinite(scale)
        moved = (_transform(torch.log1p(rows.abs()), rows >= 0, exponent) - mean) / torch.where(scale > 0, scale, torch.ones_like(scale))
        moved = torch.where(good[None, :], moved, rows)
        out[:, start + columns] = torch.where(torch.isfinite(rows), moved, torch.nan)
    bound = float(torch.finfo(torch.float32).max)
    return out.clamp(-bound, bound)
