"""Ordinal encoding of a table's columns, fitted on the training rows only."""
import numpy as np
import pandas as pd


def _holds_labels(series):
    return isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(series.dtype)


def _missing(series):
    mask = series.isna()
    if _holds_labels(series):
        mask = mask | series.astype(object).eq("")
    return mask


def _key(value):
    return f"{type(value).__name__}:{value}"


def _key_or_none(value):
    return _key(value) if pd.notna(value) else None


class TrainFittedEncoder:
    """One float32 output column per input column.

    A numeric column keeps its values. Every other column (text, categorical, boolean), and a numeric column whose training values are
    all 0 or 1, becomes the rank of its value among the values of the training rows; a missing value and a value that the training rows
    do not hold become NaN. Nothing is fitted on the rows passed to `transform`.
    """

    def __init__(self, mode="numeric"):
        if mode != "numeric":
            raise ValueError("TrainFittedEncoder: the only mode is 'numeric'")
        self._names = None
        self._ranks = {}

    def fit_transform(self, X):
        self._names = tuple(str(column) for column in X.columns)
        self._ranks = {}
        for column in X.columns:
            series = X[column]
            ranked = pd.api.types.is_bool_dtype(series.dtype) or _holds_labels(series)
            if not ranked:
                present = series.dropna()
                ranked = present.nunique() <= 2 and set(present.unique()).issubset({0, 1})
            if ranked:
                keys = series.mask(_missing(series)).dropna().map(_key)
                self._ranks[str(column)] = {key: rank for rank, key in enumerate(sorted(keys.unique().tolist()))}
        return self._encode(X)

    def transform(self, X):
        if self._names is None:
            raise ValueError("TrainFittedEncoder: call fit_transform first")
        names = tuple(str(column) for column in X.columns)
        if names != self._names:
            raise ValueError(f"the columns differ from the training columns: {names} != {self._names}")
        return self._encode(X)

    def _encode(self, X):
        out = np.empty((len(X), len(X.columns)), dtype=np.float32)
        for position, column in enumerate(X.columns):
            series = X[column]
            ranks = self._ranks.get(str(column))
            if ranks is None:
                out[:, position] = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32)
            else:
                keys = series.mask(_missing(series).to_numpy()).map(_key_or_none)
                out[:, position] = keys.map(ranks).to_numpy(dtype=np.float32, na_value=np.nan)
        return out
