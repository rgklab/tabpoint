"""scikit-learn estimators around the released prediction protocol.

`fit` stores the training table as the model's context (nothing is trained); `predict` / `predict_proba` read the context and the rows to
predict in one or more forward passes. A row's prediction depends on the training table and that row only (inductive): the same row gets
the same prediction alone, in any batch and in any order.
"""
from __future__ import annotations

import contextlib
import gc
import os
import random
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ._impl._runtime import SETTINGS

# How much computation a prediction takes: test-time views x applications of the shared blocks (4 per round).
#   default mode: 8 views x 12 rounds; a LARGE table 4 views x 10 rounds.
#   fast mode:    4 views x 12 rounds; a LARGE table 4 views x 10 rounds; with more than 10 classes 2 views per sub-task of the output coding.
# LARGE = at least 30,000 training rows and 1,000,000 cells (training rows, of which at most 100,000 are read at a time, x feature columns),
# or at least 4,000,000 cells. The rule keeps the eight cross-validation fits of a large table within an hour on one GPU.
# With large_tables="full" a large table is read as any other table: more accurate, and 2.4 times the computation.
_LARGE_ROWS = 30_000
_LARGE_CELLS = 1_000_000
_HUGE_CELLS = 4_000_000
_DEPTH = 48                # applications of the shared blocks = 12 rounds of 4


def _reading(mode: str, rows: int, columns: int, classes: int, large_tables: str = "rule") -> tuple[int, int]:
    """(views, block applications) for a table of this size."""
    rows = min(rows, _PROTOCOL["cap"])
    cells = rows * columns
    large = large_tables == "rule" and ((rows >= _LARGE_ROWS and cells >= _LARGE_CELLS) or cells >= _HUGE_CELLS)
    if mode == "default":
        return (4, 40) if large else (8, _DEPTH)
    views, depth = (4, 40) if large else (4, _DEPTH)
    if classes > 10:
        views = 2
    return views, depth


# The protocol of the reported results. These are not tuning knobs: changing one changes what is being evaluated.
_PROTOCOL = dict(cap=100_000, chunk=16_000, impute="none", drop_missing=1., serving="default", keep_empty=0, columns=500, bags=8,
                 cells=4_000_000, cell_bags=4, views=8, dup=0., recipe="transforms", counts=50, select=0, onepass=0)


_ASKED = {"flash_attention": False, "missing": ""}      # what set_speed_options was asked for, for speed_status


def set_speed_options(compile: bool | None = None, flash_attention_from: int | None = None, fused_kernels: bool | None = None) -> None:
    """Execution options for a GPU; the computation stays the same up to half-precision rounding. Call before the first prediction of a process.

    compile: compiled execution of the trunk. With `fused_kernels` (the default) the trunk runs through fused Triton kernels on tables of
        every size; without them, torch.compile runs the trunk's round on tables of at least 150,000 cells.
    fused_kernels: False keeps torch.compile's round as the compiled path (the path of versions up to 0.2.1). Needs `triton`, as
        torch.compile does; when a kernel fails on a machine the library warns once and continues on torch.compile's round.
    flash_attention_from: use FlashAttention-4 (package `flash_attn` with the `cute` backend, `pip install flash-attn-4==4.0.0b44`) for
        column-attention calls of at least this many query rows (the reported runs: 2048); 0 switches it off. When the package can not
        be imported the library warns and keeps PyTorch's own attention kernel; `speed_status` then says "not installed".
    """
    if compile is not None:
        SETTINGS["POINT_COMPILE"] = "1" if compile else ""
    if fused_kernels is not None:
        SETTINGS["POINT_FAST_TRITON"] = "1" if fused_kernels else "0"
    if flash_attention_from is not None:
        rows = int(flash_attention_from)
        _ASKED.update(flash_attention=rows > 0, missing="")
        if rows > 0:
            try:
                from flash_attn.cute import flash_attn_func  # noqa: F401
            except Exception as error:      # not installed, or an older flash_attn without this backend
                warnings.warn(f"tabpoint: FlashAttention-4 is not available here ({type(error).__name__}); long attention calls keep PyTorch's "
                              "own kernel (same results up to rounding, slower on long tables). Install it with: pip install flash-attn-4==4.0.0b44",
                              RuntimeWarning, stacklevel=2)
                _ASKED["missing"] = type(error).__name__
                rows = 0
        SETTINGS["POINT_FA4_TOKENS"] = str(rows)


def speed_status() -> dict[str, str]:
    """What the execution options do in this process: `{"compile": ..., "flash_attention": ..., "fused_kernels": ...}`.

    Each value is "off" (not switched on), "on", "not installed" (the option was switched on and its package, FlashAttention-4 or triton,
    can not be imported here) or "failed" (the option was switched on and stopped working on this machine during a prediction; the
    library warned once and continued on the plain path). The options act on a GPU only. A harness that reports timings can check
    this after `warm_up`.
    """
    from ._impl import compiled, fast_kernels, trunk
    status = {"compile": "off", "flash_attention": "off", "fused_kernels": "off"}
    if SETTINGS.get("POINT_COMPILE", "") == "1":
        status["compile"] = "failed" if compiled.STATE.get("disabled") else "on"
        if SETTINGS.get("POINT_FAST_TRITON", "1") != "0":
            status["fused_kernels"] = "not installed" if not fast_kernels.HAS_TRITON else ("failed" if compiled.STATE.get("triton_disabled") else "on")
    if _ASKED["flash_attention"]:
        status["flash_attention"] = "not installed" if _ASKED["missing"] else ("failed" if trunk._FA4.get("failed") else "on")
    return status


# The released weights: "<account>/<repository>@<commit>" on the Hugging Face Hub (the final release weights; model.safetensors has the
# SHA-256 423837a45f862600c5cbc13cedd7c1719b6b1aaabf01c90f77a3030c82e6e5cd). The benchmark entries submitted before 2026-12-28 used the
# revision a1086a03f8cad284b420938a80de3176525696c0 (SHA-256 781069da9f588ff996733d047fdc1b4927a69f4eaa57a57e7a2066b0fb59ef4c), which
# `checkpoint="kingofabs/tabpoint@a1086a03f8cad284b420938a80de3176525696c0"` still loads.
DEFAULT_WEIGHTS: str | None = "kingofabs/tabpoint@97c8abd80ea18dcf620a88a8ed96cd61d463cf42"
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


def warm_up(checkpoint: str | None = None, device: str | None = None) -> None:
    """Load the weights and, with the compile option switched on, compile the trunk's kernels now instead of inside the first prediction.

    Cheap passes (2 views, 1 round) over fixed synthetic tables: one just above the compiled path's size and, with the fused kernels, one
    with more than 32 columns (the second variant of the row-attention kernel). They read no data of the caller, draw no random numbers
    and leave the random number generators as they were. Meant for a harness that warms a process up before it starts timing; a table
    that needs another specialization still compiles it inside its own prediction."""
    load_weights(checkpoint, device)
    if SETTINGS.get("POINT_COMPILE", "") != "1" or _device(device).startswith("cpu"):
        return
    shapes = [(5_600, 30, 4_800)]                                  # 168,000 cells: torch.compile's round starts at 150,000
    if speed_status()["fused_kernels"] == "on":
        shapes.append((1_200, 40, 1_000))
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            for rows, columns, context in shapes:
                grid = np.arange(rows * columns, dtype=np.float64).reshape(rows, columns)
                table = np.sin(0.37 * grid) + 0.01 * (grid % 7)    # fixed values, no random numbers
                labels = np.arange(rows) % 2
                model = TabPOINTClassifier(checkpoint=checkpoint, device=device)
                model._reading_override = (2, 4)
                model.fit(table[:context], labels[:context]).predict_proba(table[context:])
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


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
    mode: "default" - the protocol of the reported results: 8 test-time views and 12 rounds of the shared blocks; a large table (at
        least 30,000 training rows and 1,000,000 cells = training rows x columns, or at least 4,000,000 cells) 4 views and 10 rounds.
        "fast" - the same weights with half the views: 4 views and 12 rounds, large tables as in the default mode, and 2 views per
        sub-task of the output coding with more than 10 classes.
    checkpoint: the weights: a folder (config.json + model.safetensors) or a Hugging Face repository `account/name@revision`;
        default: the environment variable TABPOINT_CHECKPOINT when it is set, otherwise the released weights (`DEFAULT_WEIGHTS`, a pinned
        commit on the Hugging Face Hub, downloaded once into the Hugging Face cache).
    device: "cuda" (also "cuda:1", ...) or "cpu"; default: the GPU when there is one. On a GPU the network runs in half precision
        (the reported results); on the CPU in single precision, which is slow on all but small tables.
    batch_rows: the least number of rows to predict per forward pass. A forward holds as many rows as fit 16,000,000 table cells next to
        the context, so that the context is computed once per view where the GPU allows; both numbers are reduced automatically when a
        forward does not fit the GPU. Predictions do not depend on them beyond half-precision rounding.
    column_subsets_below_rows: a table wider than 500 columns is read in subsets of 500 columns when it holds more than 2,000,000 cells
        or at least twenty times as many columns as training rows (see the README); with N > 0 here when it holds more than 2,000,000
        cells or fewer than N training rows, and the table is then read as in version 0.5.0: 8 random subsets whatever its width, and
        no reading of sparse columns (a rule for very wide tables with a few dozen rows, e.g. spectra).
    rule_rows: the number of training rows at which the size rules of the reading are evaluated; default: the rows given to `fit`. A harness
        that fits the model on folds of one table and then on the whole table passes the whole table's row count to every fit, so that the
        folds and the refit read the table in the same way. It changes nothing but which size rule applies.
    large_tables: "rule" - a large table is read with 4 views and 10 rounds (see `mode`), which keeps its computation within the time
        limits of benchmarks that fit a table eight times in an hour. "full" - a large table is read as every other table (the default
        mode: 8 views and 12 rounds): more accurate on large tables, and 2.4 times the computation there. Use "full" when time allows.
    more_rows: False - a table that one pass can not hold is read 4,000,000 cells at a time, so a pass of a table with 500 columns
        reads 8,000 training rows. True - such a table is read with more rows per pass, by the size of the table alone (`rule_rows`):
        up to 500,000 training rows 16,000,000 cells per pass, in those passes whose view applies the identity or the power transform
        (4 of the 8 passes of large_tables="full"; 2 of the 4 of a large table under "rule"); longer tables 8,000,000 cells per pass in
        4 passes where a pass then reads at least 1.5 times the rows, and those read in column subsets stay as they are. A table that
        one pass holds, or a pass that is already near the cap of 100,000 rows, is not changed. More accurate on tables with many
        columns and many rows; a pass of 16,000,000 cells needs up to 72 GB on the GPU and, with many rows to predict, up to twice the
        time. Use it together with large_tables="full" when time and memory allow.
    random_state: 0 - the random draws of the reported results (the default; every release before 0.4.1 computes exactly this).
        An integer N > 0 gives another set of draws for the same reading: N is mixed into the seed of every random generator of the
        predictor - the sign flips, class orders and category orders of the views after the first, the row and column subsets of tables
        that are read in parts, and the code book of tables with more than 10 classes. The weights and the reading do not change, so
        runs with different N show the spread of a result over the predictor's own randomness (a benchmark's "seeds").
    """

    def __init__(self, mode: str = "default", checkpoint: str | None = None, device: str | None = None, batch_rows: int = 16_000,
                 column_subsets_below_rows: int = 0, rule_rows: int | None = None, large_tables: str = "rule", more_rows: bool = False,
                 random_state: int = 0):
        self.mode = mode
        self.checkpoint = checkpoint
        self.device = device
        self.batch_rows = batch_rows
        self.column_subsets_below_rows = column_subsets_below_rows
        self.rule_rows = rule_rows
        self.large_tables = large_tables
        self.more_rows = more_rows
        self.random_state = random_state

    def _state(self) -> int:
        state = 0 if self.random_state is None else self.random_state
        if isinstance(state, bool) or not isinstance(state, (int, np.integer)) or state < 0:
            raise ValueError(f"random_state must be a non-negative integer, got {self.random_state!r}")
        return int(state)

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
        if self.large_tables not in ("rule", "full"):
            raise ValueError(f"large_tables must be 'rule' or 'full', got {self.large_tables!r}")
        state = self._state()
        rows = int(self.rule_rows) if self.rule_rows else len(self._context)
        views, depth = _reading(self.mode, rows, self.n_features_in_, n_out or 1, self.large_tables)
        views, depth = getattr(self, "_reading_override", None) or (views, depth)
        chunk = int(self.batch_rows)
        cells = int(SETTINGS.get("POINT_ONEPASS_CELLS", "0"))
        with _settings(POINT_COLUMN_ROWS=int(self.column_subsets_below_rows), TABPOINT_DEVICE=_device(self.device), POINT_VIEWS_REG=views,
                       POINT_SEED=int(state)):
            model = protocol._load(self._checkpoint())
            model.eval_depth = depth
            try:
                while True:      # when a forward does not fit the GPU: first fewer cells per forward (down to 4,000,000), then fewer rows to predict; the context is never reduced
                    try:
                        options = dict(_PROTOCOL, chunk=chunk, views=views, onepass=cells, more_rows=int(bool(self.more_rows)), rule_rows=rows)
                        return np.asarray(protocol.diffusion_predict(self._checkpoint(), self._context, self._targets, query, task, n_out=n_out, **options))
                    except torch.OutOfMemoryError:
                        if chunk <= 250 and cells <= 4_000_000:
                            raise
                    gc.collect()
                    torch.cuda.empty_cache()
                    if cells > 4_000_000:
                        cells = max(4_000_000, cells // 2)
                    else:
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
        self.__dict__.pop("_calibration", None)      # the held-out part of predict_quantiles belongs to the fitted table
        return self

    def predict(self, X) -> np.ndarray:
        check_is_fitted(self, "_context")
        if len(X) == 0:
            return np.zeros(0)
        return self._run(X, "regression", None).reshape(-1)

    def predict_quantiles(self, X, quantiles=None) -> np.ndarray:
        """Quantiles of a predictive distribution for every row: an array (rows, levels). `quantiles` None gives the 999 levels
        0.001, 0.002, ... 0.999; otherwise the levels asked for (strictly between 0 and 1).

        The distribution needs no training: the point prediction of a row is a weighted mean of the training targets, and the same
        weights give a distribution over these targets. Its shape and its width are chosen once per fitted table on held-out training
        rows (five more reads of the training rows, so the first call takes about six times a prediction); no target of a row to
        predict is used, and a row's quantiles do not depend on the other rows. For tables of up to 10,000 training rows."""
        with _settings(POINT_SEED=self._state()):
            return self._predict_quantiles(X, quantiles)

    def _predict_quantiles(self, X, quantiles):
        from ._impl import distribution
        check_is_fitted(self, "_context")
        levels = distribution.LEVELS if quantiles is None else np.asarray(quantiles, np.float64).reshape(-1)
        if len(X) == 0:
            return np.zeros((0, len(levels)))
        if np.shape(X)[1] != self.n_features_in_:
            raise ValueError(f"{np.shape(X)[1]} feature columns, fitted with {self.n_features_in_}")
        query = _frame(X, list(self._context.columns))
        if "_calibration" not in self.__dict__:
            self._calibration = distribution.calibrate(self, self._context, self._targets)
        return distribution.quantiles(self, self._context, self._targets, query, self._calibration, quantiles)
