# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log, seeded
import warnings
import numpy as np
import torch
TEMPERATURES = (2.0, 1.0, 0.5, 0.35, 0.25)
KAPPAS = (0.1, 0.01, 0.001, 0.0001)
FAMILIES = ('LL', 'LS', 'LQ')
STANDING = 'mean T=2'
MARGIN = 0.05
CLAMP = 3.0
HULL = 0.999
Z = 3.0
OFFICIAL_FAMILIES = FAMILIES
OFFICIAL = '+'.join(OFFICIAL_FAMILIES)
SEED = 43
FOLD_ROWS = 5000
MIN_ROWS = 50
BLOCK = 4000
BUDGET = 16000000000.0

def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))

def standardize(sx, qx):
    s, q = (np.asarray(sx, np.float64), np.asarray(qx, np.float64))
    s, q = (np.where(np.isfinite(s), s, np.nan), np.where(np.isfinite(q), q, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean, std = (np.nanmean(s, 0), np.nanstd(s, 0))
    keep = np.isfinite(std) & (std > 0)
    return (np.nan_to_num((s[:, keep] - mean[keep]) / std[keep]), np.nan_to_num((q[:, keep] - mean[keep]) / std[keep]))

def width(d, family):
    return {'LL': d, 'LS': 2 * d, 'LQ': d + d * (d + 1) // 2}[family]

def expand(x, family):
    if family == 'LL':
        return x
    if family == 'LS':
        return torch.cat((x, x * x), 1)
    if family == 'LQ':
        a, b = torch.triu_indices(x.shape[1], x.shape[1], device=x.device)
        return torch.cat((x, x[:, a] * x[:, b]), 1)
    raise ValueError(family)

@torch.no_grad()
def local_fits(p, xs, y, xq, families, temperatures=TEMPERATURES, kappas=KAPPAS, step=512):
    out = {}
    logp = p.double().clamp_min(1e-300).log()
    centre = y.mean()
    y = y - centre
    for family in families:
        fs, fq = (expand(xs, family), expand(xq, family))
        m = fs.shape[1]
        products, fy = ((fs[:, :, None] * fs[:, None, :]).reshape(len(fs), m * m), fs * y[:, None])
        for lo in range(0, len(xq), step):
            q = fq[lo:lo + step]
            for t in temperatures:
                w = torch.softmax(logp[lo:lo + step] * (2.0 / t), -1)
                mean_y, mean_f = (w @ y, w @ fs)
                cov = (w @ products).reshape(-1, m, m) - mean_f[:, :, None] * mean_f[:, None, :]
                cross = w @ fy - mean_f * mean_y[:, None]
                var = cov.diagonal(dim1=1, dim2=2).clamp_min(0.0)
                bound = CLAMP * var.sqrt()
                offset = torch.maximum(torch.minimum(q - mean_f, bound), -bound)
                if HULL:
                    order = w.sort(-1, descending=True)
                    inside = order.values.cumsum(-1) - order.values < HULL
                    labels = y[order.indices]
                    low = torch.where(inside, labels, torch.inf).amin(-1)
                    high = torch.where(inside, labels, -torch.inf).amax(-1)
                    del order, inside, labels
                for kappa in kappas:
                    slope, info = torch.linalg.solve_ex(cov + torch.diag_embed(kappa * var + 1e-09), cross[:, :, None])
                    fit = mean_y + (slope[:, :, 0] * offset).sum(-1)
                    if HULL:
                        fit = torch.maximum(torch.minimum(fit, high), low)
                    fit = centre + fit
                    fit[info != 0] = torch.nan
                    out.setdefault(f'{family} T={t:g} k={kappa:g}', []).append(fit)
                del w, cov
        del products, fy, fs, fq
    return {k: torch.cat(v) for k, v in out.items()}

def usable(families, rows, d):
    return tuple((f for f in families if d > 0 and rows * width(d, f) ** 2 * 8 <= BUDGET))

def candidates(attention, sx, sy, qx, families, stream=None):
    xs, xq = standardize(sx, qx)
    out = {}
    if stream is not None:
        state = {}

        def consume(p, a, b):
            if 'y32' not in state:
                state.update(y32=torch.as_tensor(np.asarray(sy, np.float32)).to(p.device), xs=torch.as_tensor(xs, device=p.device), y=torch.as_tensor(np.asarray(sy, np.float64), device=p.device), next=0)
            if a != state['next']:
                raise RuntimeError('the pieces of query rows must come in order')
            state['next'] = b
            out.setdefault(STANDING, []).append(np.asarray((p @ state['y32']).cpu().numpy(), np.float64))
            if families and xs.shape[1]:
                fits = local_fits(p, state['xs'], state['y'], torch.as_tensor(xq[a:b], device=p.device), families)
                for k, v in fits.items():
                    out.setdefault(k, []).append(v.cpu().numpy())
        stream(sx, sy, qx, consume)
        if state.get('next', 0) != len(qx):
            raise RuntimeError('the stream did not cover every query row')
        return {k: np.concatenate(v) for k, v in out.items()}
    for lo in range(0, len(qx), BLOCK):
        standing, p = attention(sx, sy, qx[lo:lo + BLOCK])
        out.setdefault(STANDING, []).append(np.asarray(standing, np.float64))
        if families and xs.shape[1]:
            xs_t, y_t = (torch.as_tensor(xs, device=p.device), torch.as_tensor(np.asarray(sy, np.float64), device=p.device))
            fits = local_fits(p, xs_t, y_t, torch.as_tensor(xq[lo:lo + BLOCK], device=p.device), families)
            for k, v in fits.items():
                out.setdefault(k, []).append(v.cpu().numpy())
        del p
    return {k: np.concatenate(v) for k, v in out.items()}

def folds(n):
    order = np.random.default_rng(seeded(SEED)).permutation(n)
    return [np.sort(f) for f in (np.array_split(order, 5) if n <= FOLD_ROWS else [order[:n // 10]])]

def choose(held_out, allowed, margin=MARGIN):
    pool = [k for k in held_out if k.split()[0] in allowed and np.isfinite(held_out[k])]
    best = min(pool, key=held_out.get) if pool else STANDING
    return best if held_out[best] < (1 - margin) * held_out[STANDING] else STANDING

def validated(attention, sx, sy, qx, families=('LL',), margin=MARGIN, details=False, stream=None):
    sx, qx, sy = (np.asarray(sx), np.asarray(qx), np.asarray(sy, np.float64))
    requested = list(families)
    families = usable(families, len(sy), standardize(sx, qx)[0].shape[1]) if len(sy) >= MIN_ROWS else ()
    test = candidates(attention, sx, sy, qx, families, stream)
    test = {k: v for k, v in test.items() if k == STANDING or np.isfinite(v).all()}
    out = dict(standing=test[STANDING], readouts={}, families=list(families), requested=requested)
    if not families:
        return out
    parts = []
    for fold in folds(len(sy)):
        rest = np.setdiff1d(np.arange(len(sy)), fold)
        parts.append((fold, candidates(attention, sx[rest], sy[rest], sx[fold], families, stream)))
    rows = np.concatenate([fold for fold, _ in parts])
    held = {k: np.concatenate([c[k] for _, c in parts]) for k in test if all((k in c for _, c in parts))}
    held_out = {k: rmse(v, sy[rows]) for k, v in held.items()}
    gain = {k: (held[STANDING] - sy[rows]) ** 2 - (v - sy[rows]) ** 2 for k, v in held.items() if k != STANDING}
    z = {k: float(g.mean() / max(g.std() / np.sqrt(len(g)), 1e-300)) for k, g in gain.items()}
    z[STANDING] = 0.0
    if details:
        out.update(test=test, held_out=held_out, z={k: v for k, v in z.items() if k != STANDING})
    for i in range(len(families)):
        setting = choose(held_out, families[:i + 1], margin)
        out['readouts']['+'.join(families[:i + 1])] = dict(prediction=test[setting], setting=setting, held_out=held_out[setting], held_out_standing=held_out[STANDING], z=z[setting], significant=test[setting] if z[setting] > Z else test[STANDING])
    return out
