# Generated from the evaluation code that produced the reported results; do not edit by hand.
from ._runtime import SETTINGS, _log
import numpy as np

def features(train, test):
    import pandas as pd
    from .encoding import TrainFittedEncoder
    prep = TrainFittedEncoder('numeric')
    context = np.asarray(prep.fit_transform(train), dtype=np.float32)
    query = np.asarray(prep.transform(test), dtype=np.float32)
    if context.shape[1] != train.shape[1]:
        raise RuntimeError('the preprocessor does not keep one output column per input column')
    for c, name in enumerate(train.columns):
        if not pd.api.types.is_numeric_dtype(train[name].dtype) or pd.api.types.is_bool_dtype(train[name].dtype):
            continue
        s = pd.to_numeric(train[name], errors='coerce').to_numpy(dtype=np.float64)
        q = pd.to_numeric(test[name], errors='coerce').to_numpy(dtype=np.float64)
        mean, std = (np.nanmean(s), np.nanstd(s))
        if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
            continue
        context[:, c], query[:, c] = (((s - mean) / std).astype(np.float32), ((q - mean) / std).astype(np.float32))
    return (context, query)
