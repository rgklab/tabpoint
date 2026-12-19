"""scikit-learn estimators around the released prediction protocol.

`fit` stores the training table as the model's context (nothing is trained); `predict` / `predict_proba` read the context and the rows to
predict in one or more forward passes. A row's prediction depends on the training table and that row only (inductive): the same row gets
the same prediction alone, in any batch and in any order.
"""
from __future__ import annotations

import contextlib
import gc
import os
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ._impl._runtime import SETTINGS

# The fast mode reads large tables with less computation; small tables are read exactly as in the default mode.
_FAST_CELLS = 300_000      # training rows (at most 100,000 are read at a time) x feature columns
_FAST_LONG_ROWS = 30_000
_DEPTH = 48                # applications of the shared blocks = 12 rounds of 4


def _fast_rules(rows: int, columns: int, classes: int) -> tuple[int, int]:
    """(views, block applications) of the fast mode for a table of this shape; (8, 48) is the default mode."""
    rows = min(rows, _PROTOCOL["cap"])
    cells = rows * columns
    views, depth = 8, _DEPTH
    if classes > 10:
        views = 2                              # per sub-task of the output coding
    if cells >= _FAST_CELLS:
        depth = 40                             # 10 rounds
        if rows >= _FAST_LONG_ROWS and classes <= 10:
            views = 4
    return views, depth


# The protocol of the reported results. These are not tuning knobs: changing one changes what is being evaluated.
_PROTOCOL = dict(cap=100_000, chunk=16_000, impute="none", drop_missing=1., serving="default", keep_empty=0, columns=500, bags=8,
                 cells=4_000_000, cell_bags=4, views=8, dup=0., recipe="transforms", counts=50, select=0, onepass=0)


def set_speed_options(compile: bool | None = None, flash_attention_from: int | None = None) -> None:
    """Execution options; the computation stays the same up to half-precision rounding. Call before the first prediction of a process.

    compile: torch.compile for the trunk's round on tables of at least 150,000 cells (pays off on large tables only).
    flash_attention_from: use FlashAttention-4 (package `flash_attn` with the `cute` backend) for column-attention calls of at least
        this many query rows (the reported runs: 2048); 0 switches it off.
    """
    if compile is not None:
        SETTINGS["POINT_COMPILE"] = "1" if compile else ""
    if flash_attention_from is not None:
        rows = int(flash_attention_from)
        if rows > 0:
            try:
                from flash_attn.cute import flash_attn_func  # noqa: F401
            except Exception as error:      # not installed, or an older flash_attn without this backend
                warnings.warn(f"tabpoint: FlashAttention-4 is not available here ({type(error).__name__}); long attention calls keep PyTorch's "
                              "own kernel (same results up to rounding, slower on long tables). Install it with: pip install --pre flash-attn-4",
                              RuntimeWarning, stacklevel=2)
                rows = 0
        SETTINGS["POINT_FA4_TOKENS"] = str(rows)


# The released weights: "<organization>/<repository>@<commit>" on the Hugging Face Hub. Set at the public release.
DEFAULT_WEIGHTS: str | None = None
_FOLDERS: dict[str, str] = {}


def _weights_folder(checkpoint: str | None) -> str:
    """The folder with config.json and model.safetensors: a local folder, or a Hugging Face repository `organization/name[@revision]`
    (downloaded once into the Hugging Face cache; pin a commit as the revision for reproducible results)."""
    spec = checkpoint or os.environ.get("TABPOINT_CHECKPOINT") or DEFAULT_WEIGHTS
    if not spec:
        raise ValueError("TabPOINT needs its weights: pass checkpoint=<folder or organization/name@revision> "
                         "or set the environment variable TABPOINT_CHECKPOINT")
    spec = str(spec)
    if spec not in _FOLDERS:
        if os.path.isdir(spec):
            _FOLDERS[spec] = spec
        else:
            repo, _, revision = spec.partition("@")
            if repo.count("/") != 1 or repo.startswith((".", "/", "~")):
                raise FileNotFoundError(f"{spec}: neither a folder nor a Hugging Face repository (organization/name[@revision])")
            from huggingface_hub import snapshot_download
            _FOLDERS[spec] = snapshot_download(repo, revision=revision or None, allow_patterns=["config.json", "model.safetensors"])
    return _FOLDERS[spec]


def _device(device: str | None) -> str:
    return str(device) if device else ("cuda" if torch.cuda.is_available() else "cpu")


@contextlib.contextmanager
def _settings(**values):
    """The per-call settings of the internal modules, restored afterwards."""
    before = {key: SETTINGS.get(key) for key in values}
    SETTINGS.update({key: str(value) for key, value in values.items()})
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                SETTINGS.pop(key, None)
            else:
                SETTINGS[key] = value


def load_weights(checkpoint: str | None = None, device: str | None = None) -> None:
    """Load the weights onto the device now; otherwise the first prediction loads them. Arguments as for the estimators."""
    from ._impl import protocol
    with _settings(TABPOINT_DEVICE=_device(device)):
        protocol._load(_weights_folder(checkpoint))


def _frame(X, columns=None) -> pd.DataFrame:
    """The table as a DataFrame with string column names. An infinite value counts as missing."""
    if isinstance(X, pd.DataFrame):
        frame = X.reset_index(drop=True)
    else:
        frame = pd.DataFrame(np.asarray(X))
        if frame.dtypes.eq(object).any():
            frame = frame.infer_objects()
    frame.columns = [str(c) for c in frame.columns] if columns is None else columns
    floats = np.flatnonzero([pd.api.types.is_float_dtype(kind) for kind in frame.dtypes])
    if len(floats):
        infinite = np.isinf(frame.iloc[:, floats].to_numpy(dtype=np.float64, na_value=np.nan))
        if infinite.any():
            frame = frame.copy()
            for j in np.flatnonzero(infinite.any(axis=0)):
                frame.isetitem(floats[j], frame.iloc[:, floats[j]].where(~infinite[:, j]))
    return frame


class _TabPOINT(BaseEstimator):
    """Parameters
    mode: "default" - the protocol of the reported results; "fast" - the same weights read with less computation on large tables:
        2 views per sub-task with more than 10 classes, 10 rounds instead of 12 from 300,000 cells (training rows x columns) on, and
        4 views from 30,000 training rows on. Tables below these sizes get the default mode's prediction.
    checkpoint: the weights: a folder (config.json + model.safetensors) or a Hugging Face repository `organization/name@revision`;
        default: the environment variable TABPOINT_CHECKPOINT.
    device: "cuda" (also "cuda:1", ...) or "cpu"; default: the GPU when there is one. On a GPU the network runs in half precision
        (the reported results); on the CPU in single precision, which is slow on all but small tables.
    batch_rows: rows to predict per forward pass (halved automatically when a pass does not fit the GPU; predictions do not depend on it).
    column_subsets_below_rows: a table wider than 500 columns is read in 8 subsets of 500 columns when it holds more than 2,000,000 cells;
        with N > 0 here also when it has fewer than N training rows (a rule for very wide tables with a few dozen rows, e.g. spectra).
    """

    def __init__(self, mode: str = "default", checkpoint: str | None = None, device: str | None = None, batch_rows: int = 16_000,
                 column_subsets_below_rows: int = 0):
        self.mode = mode
        self.checkpoint = checkpoint
        self.device = device
        self.batch_rows = batch_rows
        self.column_subsets_below_rows = column_subsets_below_rows

    def _checkpoint(self) -> str:
        return _weights_folder(self.checkpoint)

    def _store(self, X, y):
        frame = _frame(X)
        if len(frame) != len(y):
            raise ValueError(f"{len(frame)} rows, {len(y)} targets")
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        self._context = frame
        return frame

    def _run(self, X, task, n_out):
        from ._impl import protocol
        check_is_fitted(self, "_context")
        if np.shape(X)[1] != self.n_features_in_:
            raise ValueError(f"{np.shape(X)[1]} feature columns, fitted with {self.n_features_in_}")
        query = _frame(X, list(self._context.columns))
        if self.mode not in ("default", "fast"):
            raise ValueError(f"mode must be 'default' or 'fast', got {self.mode!r}")
        views, depth = (8, _DEPTH) if self.mode == "default" else _fast_rules(len(self._context), self.n_features_in_, n_out or 1)
        chunk = int(self.batch_rows)
        with _settings(POINT_COLUMN_ROWS=int(self.column_subsets_below_rows), TABPOINT_DEVICE=_device(self.device), POINT_VIEWS_REG=views):
            model = protocol._load(self._checkpoint())
            model.eval_depth = depth
            try:
                while True:      # rows to predict per forward are halved when a forward does not fit the GPU; the context is never reduced
                    try:
                        options = dict(_PROTOCOL, chunk=chunk, views=views)
                        return np.asarray(protocol.diffusion_predict(self._checkpoint(), self._context, self._targets, query, task, n_out=n_out, **options))
                    except torch.OutOfMemoryError:
                        if chunk <= 250:
                            raise
                    gc.collect()
                    torch.cuda.empty_cache()
                    chunk = max(250, chunk // 2)
            finally:
                model.eval_depth = _DEPTH


class TabPOINTClassifier(ClassifierMixin, _TabPOINT):
    """TabPOINT for classification. Any number of classes (more than 10: error-correcting output codes over 10-class reads)."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_, codes = np.unique(y, return_inverse=True)
        self._store(X, codes)
        self._targets = codes.astype(np.int64)
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "_context")
        if len(self.classes_) == 1 or len(X) == 0:      # one class in the training rows: nothing to predict
            return np.ones((len(X), len(self.classes_))) / len(self.classes_)
        p = self._run(X, "classification", len(self.classes_))
        return p[:, :len(self.classes_)]

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class TabPOINTRegressor(RegressorMixin, _TabPOINT):
    """TabPOINT for regression."""

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if not np.isfinite(y).all():
            raise ValueError("the regression targets must be finite")
        self._store(X, y)
        self._targets = y
        return self

    def predict(self, X) -> np.ndarray:
        check_is_fitted(self, "_context")
        if len(X) == 0:
            return np.zeros(0)
        return self._run(X, "regression", None).reshape(-1)
