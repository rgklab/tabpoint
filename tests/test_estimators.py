"""Tests of the public estimators. The tests that need the model are skipped unless TABPOINT_CHECKPOINT names the weights
(a folder with config.json and model.safetensors, or a Hugging Face repository "organization/name@revision"); they run on the CPU
with tiny tables when no GPU is present."""
import os
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from tabpoint import TabPOINTClassifier, TabPOINTRegressor
from tabpoint.estimators import _frame, _weights_folder

needs_weights = pytest.mark.skipif(not os.environ.get("TABPOINT_CHECKPOINT"), reason="set TABPOINT_CHECKPOINT to the weights")


RARE_ROW = 0          # the training row with the rare category in the row-subset test: outside the subsets the second view reads


def _table(rows=72, columns=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, columns))
    labels = np.array(["a", "b", "c"])[np.arange(rows) % 3]
    X[:, 0] += 4.0 * (np.arange(rows) % 3)
    return X, labels, 2.0 * X[:, 1] + 0.1 * rng.normal(size=rows)


def test_parameters_and_clone():
    model = TabPOINTClassifier(checkpoint="somewhere", device="cpu", batch_rows=128, column_subsets_below_rows=50)
    assert clone(model).get_params() == model.get_params()
    assert set(TabPOINTRegressor().get_params()) == {"mode", "checkpoint", "device", "batch_rows", "column_subsets_below_rows", "rule_rows",
                                                     "large_tables", "more_rows", "random_state"}


def test_the_reading_rules():
    from tabpoint.estimators import _reading

    assert _reading("default", 5_000, 40, 2) == (8, 48)            # the default reading: 8 views, 12 rounds
    assert _reading("default", 5_000, 40, 46) == (8, 48)
    assert _reading("default", 29_999, 400, 2) == (4, 40)          # 12,000,000 cells: a large table by its cells alone
    assert _reading("default", 40_000, 20, 1) == (8, 48)           # long, but 800,000 cells
    assert _reading("default", 40_000, 25, 1) == (4, 40)           # 30,000 rows and 1,000,000 cells: large
    assert _reading("default", 500_000, 2, 2) == (8, 48)           # at most 100,000 rows are read at a time: 200,000 cells
    assert _reading("default", 500_000, 10, 2) == (4, 40)
    assert _reading("fast", 5_000, 40, 2) == (4, 48)               # the fast mode: half the views
    assert _reading("fast", 5_000, 40, 46) == (2, 48)              # more than 10 classes: 2 views per sub-task
    assert _reading("fast", 40_000, 25, 1) == (4, 40)              # large tables as in the default mode
    assert _reading("fast", 40_000, 25, 46) == (2, 40)
    assert _reading("default", 40_000, 25, 1, "full") == (8, 48)   # large_tables="full": a large table is read as every other table
    assert _reading("default", 29_999, 400, 2, "full") == (8, 48)
    assert _reading("fast", 40_000, 25, 1, "full") == (4, 48)
    assert _reading("default", 5_000, 40, 2, "full") == (8, 48)    # no change below the rule's sizes


def test_an_unknown_large_table_setting_is_refused():
    X, labels, _ = _table()
    with pytest.raises(ValueError):
        TabPOINTClassifier(large_tables="never", checkpoint="unused").fit(X[:30], labels[:30]).predict_proba(X[30:32])


def test_the_size_rules_can_be_told_the_whole_table():
    X, labels, _ = _table()
    model = TabPOINTClassifier(rule_rows=1_000_000).fit(X, labels)
    assert model.rule_rows == 1_000_000 and len(model._context) == len(X)


def test_an_unknown_mode_is_refused():
    X, labels, _ = _table()
    with pytest.raises(ValueError):
        TabPOINTClassifier(mode="thorough", checkpoint="unused").fit(X[:30], labels[:30]).predict_proba(X[30:32])


def test_infinite_values_count_as_missing_and_the_input_is_not_changed():
    frame = pd.DataFrame({"a": [1.0, np.inf, -np.inf], "b": ["x", "y", "z"], 3: [1, 2, 3]})
    out = _frame(frame)
    assert np.isnan(out["a"].to_numpy()[1:]).all() and list(out.columns) == ["a", "b", "3"]
    assert np.isinf(frame["a"].to_numpy()[1:]).all() and list(frame.columns) == ["a", "b", 3]
    assert np.isnan(_frame(np.array([[1.0, np.inf]])).to_numpy()[0, 1])


def test_weights_must_be_named(monkeypatch):
    import tabpoint.estimators as estimators

    monkeypatch.delenv("TABPOINT_CHECKPOINT", raising=False)
    monkeypatch.setattr(estimators, "DEFAULT_WEIGHTS", None)
    with pytest.raises(ValueError):
        _weights_folder(None)
    with pytest.raises(FileNotFoundError):
        _weights_folder("not-a-folder-and-not-a-repository")


def test_the_released_weights_are_a_pinned_commit():
    import re

    import tabpoint.estimators as estimators

    assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", estimators.DEFAULT_WEIGHTS)


def test_speed_status_names_the_path(monkeypatch):
    import importlib.util
    import warnings

    import tabpoint
    import tabpoint.estimators as estimators

    monkeypatch.setitem(estimators.SETTINGS, "POINT_COMPILE", "")
    monkeypatch.setitem(estimators.SETTINGS, "POINT_FA4_TOKENS", "0")
    monkeypatch.setitem(estimators._ASKED, "flash_attention", False)
    monkeypatch.setitem(estimators._ASKED, "missing", "")
    monkeypatch.setitem(estimators.SETTINGS, "POINT_FAST_TRITON", "1")
    assert tabpoint.speed_status() == {"compile": "off", "flash_attention": "off", "fused_kernels": "off"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tabpoint.set_speed_options(compile=True, flash_attention_from=2048)
    status = tabpoint.speed_status()
    assert status["compile"] == "on"
    if importlib.util.find_spec("flash_attn") is None:
        assert status["flash_attention"] == "not installed"
        assert any("FlashAttention-4 is not available" in str(w.message) for w in caught)
    else:
        assert status["flash_attention"] in ("on", "not installed")
    assert status["fused_kernels"] == ("on" if importlib.util.find_spec("triton") is not None else "not installed")
    tabpoint.set_speed_options(fused_kernels=False)
    assert tabpoint.speed_status()["fused_kernels"] == "off"


@needs_weights
def test_the_fused_kernels_run_the_trunk_and_agree_with_the_plain_path(monkeypatch):
    """On a GPU with triton: with the compile option the trunk runs through the fused kernels, and the predictions agree with the
    uncompiled path up to half-precision rounding; the same row gets the same prediction alone and inside a batch."""
    import torch

    import tabpoint
    import tabpoint.estimators as estimators
    from tabpoint._impl import compiled, protocol

    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    X, labels, _ = _table()
    for key in ("POINT_COMPILE", "POINT_FAST_TRITON"):
        monkeypatch.setitem(estimators.SETTINGS, key, estimators.SETTINGS.get(key, ""))
    protocol._MODEL.clear()
    tabpoint.set_speed_options(compile=False)
    plain = TabPOINTClassifier().fit(X[:60], labels[:60]).predict_proba(X[60:])
    protocol._MODEL.clear()
    tabpoint.set_speed_options(compile=True, fused_kernels=True)
    model = TabPOINTClassifier().fit(X[:60], labels[:60])
    fused = model.predict_proba(X[60:])
    assert compiled.STATE["fast_triton"] > 0 and tabpoint.speed_status()["fused_kernels"] == "on"
    np.testing.assert_allclose(fused, plain, rtol=0, atol=2e-2)
    np.testing.assert_allclose(model.predict_proba(X[60:61]), fused[:1], rtol=0, atol=1e-4)
    protocol._MODEL.clear()                                                      # the next test loads the network with its own options


def test_one_class_and_zero_rows_need_no_model():
    X, _, y = _table()
    proba = TabPOINTClassifier(checkpoint="unused").fit(X[:10], np.zeros(10, dtype=int)).predict_proba(X[10:14])
    assert proba.shape == (4, 1) and np.all(proba == 1.0)
    assert TabPOINTRegressor(checkpoint="unused").fit(X, y).predict(X[:0]).shape == (0,)


def test_regression_targets_must_be_finite():
    X, _, y = _table()
    y = y.copy()
    y[3] = np.nan
    with pytest.raises(ValueError):
        TabPOINTRegressor().fit(X, y)


@needs_weights
def test_classification_is_inductive_and_pickles():
    X, labels, _ = _table()
    model = TabPOINTClassifier().fit(X[:60], labels[:60])
    proba = model.predict_proba(X[60:])
    assert proba.shape == (12, 3) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert (model.predict(X[60:]) == labels[60:]).mean() > 0.8
    alone = np.vstack([model.predict_proba(X[60 + i:61 + i]) for i in range(3)])
    np.testing.assert_allclose(alone, proba[:3], rtol=0, atol=1e-4)
    np.testing.assert_allclose(model.predict_proba(X[60:][::-1])[::-1], proba, rtol=0, atol=1e-4)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict_proba(X[60:]), proba)


@needs_weights
def test_a_context_read_in_row_subsets_stays_inductive(monkeypatch):
    """A context above the cell limit is read in row subsets, and a rare category is missing from some of them: the order of a
    categorical column's codes must not depend on which rows are predicted together."""
    import pandas as pd

    from tabpoint import estimators

    rng = np.random.default_rng(1)
    numbers = rng.normal(size=(640, 3))
    kinds = np.array(["a", "b", "c", "d"], dtype=object)[rng.integers(0, 4, 640)]
    kinds[RARE_ROW] = "rare"                                                     # one training row carries it
    labels = (numbers[:, 0] + 1.5 * (kinds == "a") - 1.5 * (kinds == "d") > 0).astype(int)
    kinds[600] = "rare"                                                          # and one row to predict
    frame = pd.DataFrame({"x0": numbers[:, 0], "x1": numbers[:, 1], "x2": numbers[:, 2], "kind": pd.Categorical(kinds)})
    monkeypatch.setitem(estimators._PROTOCOL, "cells", 1200)                     # 600 x 4 cells: row subsets of 300
    model = TabPOINTClassifier(device="cpu").fit(frame.iloc[:600], labels[:600])
    model._reading_override = (2, 4)
    together = model.predict_proba(frame.iloc[600:])
    without_the_rare_row = model.predict_proba(frame.iloc[601:])
    np.testing.assert_allclose(without_the_rare_row, together[1:], rtol=0, atol=1e-4)


@needs_weights
def test_loading_the_weights_leaves_the_generators_as_they_were():
    import torch

    import tabpoint
    from tabpoint._impl import protocol

    device = "cuda" if torch.cuda.is_available() else "cpu"
    protocol._MODEL.clear()                                                      # the next load builds the network
    torch.manual_seed(1234)
    expected = torch.rand(3), torch.rand(3, device=device)
    torch.manual_seed(1234)
    tabpoint.load_weights(device=device)
    assert torch.equal(torch.rand(3), expected[0]) and torch.equal(torch.rand(3, device=device), expected[1])


@needs_weights
def test_regression_and_mixed_columns():
    X, labels, y = _table()
    prediction = TabPOINTRegressor().fit(X[:60], y[:60]).predict(X[60:])
    assert np.corrcoef(prediction, y[60:])[0, 1] > 0.95
    rows = np.arange(len(X))
    frame = pd.DataFrame({"number": X[:, 0], "infinite": np.where(rows % 9 == 0, np.inf, X[:, 1]), "text": np.array(["u", "v", "w"])[rows % 3],
                          "category": pd.Categorical(np.array(["lo", "hi"])[rows % 2]), "flag": rows % 2 == 0,
                          "missing": np.where(rows % 5 == 0, np.nan, X[:, 2])})
    proba = TabPOINTClassifier().fit(frame.iloc[:60], labels[:60]).predict_proba(frame.iloc[60:])
    assert proba.shape == (12, 3) and np.isfinite(proba).all()


def test_quantiles_need_no_model_for_zero_rows_and_check_the_width():
    X, _, y = _table()
    model = TabPOINTRegressor(checkpoint="somewhere", device="cpu").fit(X, y)
    assert model.predict_quantiles(X[:0]).shape == (0, 999)
    assert model.predict_quantiles(X[:0], quantiles=[0.1, 0.9]).shape == (0, 2)
    with pytest.raises(ValueError, match="feature columns"):
        model.predict_quantiles(X[:3, :4])


@needs_weights
def test_predictive_quantiles():
    X, _, y = _table(rows=96)
    model = TabPOINTRegressor(device="cpu").fit(X[:72], y[:72])
    q = model.predict_quantiles(X[72:])
    assert q.shape == (24, 999) and np.isfinite(q).all()
    assert (np.diff(q, axis=1) >= 0).all()                                   # quantiles do not cross
    assert q.min() >= y[:72].min() - 3 * y[:72].std() and q.max() <= y[:72].max() + 3 * y[:72].std()
    three = model.predict_quantiles(X[72:], quantiles=[0.05, 0.5, 0.95])
    assert three.shape == (24, 3) and (three[:, 0] <= three[:, 1]).all() and (three[:, 1] <= three[:, 2]).all()
    assert np.allclose(three[:, 1], q[:, 499])                               # level 0.5 is the 500th of the 999 levels
    assert np.corrcoef(three[:, 1], model.predict(X[72:]))[0, 1] > 0.9       # the median follows the point prediction
    alone = model.predict_quantiles(X[72:73], quantiles=[0.05, 0.5, 0.95])   # a row alone gets the same quantiles
    assert np.allclose(alone, three[:1], rtol=1e-3, atol=1e-3 * y[:72].std())
    with pytest.raises(ValueError, match="between 0 and 1"):
        model.predict_quantiles(X[72:], quantiles=[0.0, 0.5])
    refit = model.fit(X[:60], y[:60])                                        # a new fit drops the held-out part of the old table
    assert "_calibration" not in refit.__dict__


def test_more_rows_is_a_parameter_and_off_by_default():
    assert TabPOINTClassifier().more_rows is False
    assert TabPOINTRegressor(more_rows=True).get_params()["more_rows"] is True


def _transforms_of_the_forwards(monkeypatch):
    """Records the numerical transform of the view of every forward pass."""
    from tabpoint._impl import predict

    seen = []
    forward = predict.label_attention

    def spy(*args, **kwargs):
        seen.append(predict.VIEW["transform"])
        return forward(*args, **kwargs)

    monkeypatch.setattr(predict, "label_attention", spy)
    return seen


@needs_weights
def test_more_rows_reads_more_rows_in_the_identity_and_power_passes(monkeypatch):
    """A table above the cell budget of a pass: with more_rows a pass reads four times the cells, in the 4 of the 8 passes whose view
    applies the identity or the power transform; without it, and on a table that a pass holds, nothing changes."""
    from tabpoint import estimators
    from tabpoint._impl import protocol

    rng = np.random.default_rng(2)
    X = rng.normal(size=(660, 4))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.1 * rng.normal(size=660)
    monkeypatch.setitem(estimators._PROTOCOL, "cells", 1200)                     # 600 x 4 cells: a pass reads 300 of the 600 rows
    monkeypatch.setattr(protocol, "MORE_ROWS_CELLS", 4800)                       # with more rows: all 600
    monkeypatch.setattr(protocol, "MORE_ROWS_CELLS_LONG", 2400)
    seen = _transforms_of_the_forwards(monkeypatch)

    released = TabPOINTRegressor(device="cpu").fit(X[:600], y[:600])
    released._reading_override = (8, 4)
    before = released.predict(X[600:])
    assert sorted(set(seen)) == ["identity", "power", "rank", "robust"] and len(seen) == 8

    del seen[:]
    more = TabPOINTRegressor(device="cpu", more_rows=True).fit(X[:600], y[:600])
    more._reading_override = (8, 4)
    after = more.predict(X[600:])
    assert seen == ["identity", "power", "identity", "power"]                   # passes 0, 1, 4, 5 of the eight
    assert np.isfinite(after).all() and not np.allclose(after, before)

    del seen[:]
    small = TabPOINTRegressor(device="cpu", more_rows=True).fit(X[:250], y[:250])     # 1,000 cells: a pass holds the table
    small._reading_override = (8, 4)
    plain = TabPOINTRegressor(device="cpu").fit(X[:250], y[:250])
    plain._reading_override = (8, 4)
    np.testing.assert_array_equal(small.predict(X[600:]), plain.predict(X[600:]))
    assert len(seen) == 16


@needs_weights
def test_more_rows_on_a_long_table_reads_four_passes_of_twice_the_cells(monkeypatch):
    """Above the row bound of the rule a pass reads twice the cells, in 4 passes with the four transforms once."""
    from tabpoint import estimators
    from tabpoint._impl import protocol

    rng = np.random.default_rng(3)
    X = rng.normal(size=(660, 4))
    labels = (X[:, 0] + X[:, 1] > 0).astype(int)
    monkeypatch.setitem(estimators._PROTOCOL, "cells", 1200)
    monkeypatch.setattr(protocol, "MORE_ROWS_CELLS", 4800)
    monkeypatch.setattr(protocol, "MORE_ROWS_CELLS_LONG", 2400)
    monkeypatch.setattr(protocol, "MORE_ROWS_TABLE", 500)                        # the table of 600 rows is "long"
    seen = _transforms_of_the_forwards(monkeypatch)
    model = TabPOINTClassifier(device="cpu", more_rows=True).fit(X[:600], labels[:600])
    model._reading_override = (8, 4)
    p = model.predict_proba(X[600:])
    assert seen == ["identity", "power", "robust", "rank"]
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
    del seen[:]
    monkeypatch.setattr(protocol, "MORE_ROWS_CELLS_LONG", 1600)                  # 400 rows per pass: under 1.5 times the 300
    near_the_cap = TabPOINTClassifier(device="cpu", more_rows=True).fit(X[:600], labels[:600])
    near_the_cap._reading_override = (8, 4)
    near_the_cap.predict_proba(X[600:])
    assert len(seen) == 8                                                        # the released reading
    monkeypatch.setattr(protocol, "MORE_ROWS_CELLS_LONG", 2400)
    del seen[:]
    whole = TabPOINTClassifier(device="cpu", more_rows=True, rule_rows=400).fit(X[:600], labels[:600])     # told a table below the bound
    whole._reading_override = (8, 4)
    whole.predict_proba(X[600:])
    assert seen == ["identity", "power", "identity", "power"]


def test_the_seed_of_a_draw():
    """random_state 0 leaves the seed of every generator as it is; N > 0 appends (1,000,003, N) to it."""
    from tabpoint._impl import _runtime
    from tabpoint.estimators import _settings

    assert _runtime.seeded(43) == 43 and _runtime.seeded([43, 10, 5, 1]) == [43, 10, 5, 1]
    with _settings(POINT_SEED=3):
        assert _runtime.seeded(43) == [43, 1_000_003, 3]
        assert _runtime.seeded([43, 10, 5, 1]) == [43, 10, 5, 1, 1_000_003, 3]
        assert _runtime.seeded(np.int64(47) + 2) == [49, 1_000_003, 3]
    assert _runtime.seeded(43) == 43


def test_the_code_book_follows_the_seed():
    from tabpoint._impl import protocol
    from tabpoint.estimators import _settings

    plain = protocol.ecoc_codebook(25)
    assert (protocol.ecoc_codebook(25) == plain).all()
    with _settings(POINT_SEED=1):
        other = protocol.ecoc_codebook(25)
        assert (protocol.ecoc_codebook(25) == other).all()
    assert other.shape == plain.shape and (other != plain).any()
    assert (protocol.ecoc_codebook(25) == plain).all()


def test_a_wrong_random_state_is_refused():
    X, labels, _ = _table()
    for bad in (-1, 1.5, "7", True):
        with pytest.raises(ValueError):
            TabPOINTClassifier(random_state=bad, checkpoint="unused").fit(X[:30], labels[:30]).predict_proba(X[30:32])


@needs_weights
def test_random_state_changes_the_draws_and_nothing_else():
    """random_state 0 is the default reading bit for bit; another state repeats itself, differs from state 0 and stays close to it."""
    X, labels, y = _table(rows=120)
    base = TabPOINTClassifier().fit(X[:90], labels[:90]).predict_proba(X[90:])
    np.testing.assert_array_equal(TabPOINTClassifier(random_state=0).fit(X[:90], labels[:90]).predict_proba(X[90:]), base)
    one = TabPOINTClassifier(random_state=1).fit(X[:90], labels[:90]).predict_proba(X[90:])
    np.testing.assert_array_equal(TabPOINTClassifier(random_state=1).fit(X[:90], labels[:90]).predict_proba(X[90:]), one)
    assert not np.array_equal(one, base) and np.abs(one - base).max() < 0.25
    assert (one.argmax(1) == base.argmax(1)).mean() > 0.9
    mean = TabPOINTRegressor().fit(X[:90], y[:90]).predict(X[90:])
    np.testing.assert_array_equal(TabPOINTRegressor(random_state=0).fit(X[:90], y[:90]).predict(X[90:]), mean)
    other = TabPOINTRegressor(random_state=2).fit(X[:90], y[:90]).predict(X[90:])
    assert not np.array_equal(other, mean) and np.corrcoef(other, mean)[0, 1] > 0.98


def test_chosen_column_subsets_recover_the_signal_and_spread_over_a_curve():
    """The chosen column subsets recover the columns that carry the signal, hold back repeated copies of one of them, and spread over the columns of a curve."""
    from tabpoint._impl import protocol

    rng = np.random.default_rng(7)
    n, c = 100, 1200
    X = rng.normal(size=(n, c)).astype(np.float32)
    y = (np.arange(n) % 10 == 0).astype(np.int64)
    X[:, 10] += 4.5 * y
    X[:, 11:36] = X[:, [10]] + 0.02 * rng.normal(size=(n, 25)).astype(np.float32)
    X[:, 400] -= 4.0 * y
    X[:, 950] += 3.8 * y
    picks = protocol._mrmr_wide_picks(X, y, True, np.zeros(c, bool), 500, 8, [n, c])
    assert len(picks) == 8 and all(len(p) == 500 and len(np.unique(p)) == 500 for p in picks)
    assert {400, 950}.issubset(set(picks[0].tolist()))
    assert len(set(range(10, 36)).intersection(set(picks[0].tolist()))) == 1

    grid = np.linspace(0.0, 20.0, c, dtype=np.float32)
    centres = rng.uniform(2.0, 18.0, size=(n, 1)).astype(np.float32)
    spec = np.exp(-0.5 * ((grid[None, :] - centres) / 1.2) ** 2) + 0.01 * rng.normal(size=(n, c)).astype(np.float32)
    spec_picks = protocol._mrmr_wide_picks(spec, centres.reshape(-1), False, None, 500, 8, [n, c])
    assert all(len(p) == 500 and p.max() - p.min() > 1000 for p in spec_picks)


def test_the_random_half_of_the_passes_reads_every_column():
    """On a table with many columns per row half of the passes are chosen and half are blocks of one random order: together the blocks hold every column."""
    from tabpoint._impl import protocol

    rng = np.random.default_rng(1)
    for n, c in ((100, 10000), (92, 6772), (100, 2048), (30, 640)):
        X = rng.normal(size=(n, c)).astype(np.float32)
        y = (np.arange(n) % 4 == 0).astype(np.int64)
        passes = max(8, 2 * max(4, -(-c // 500)))
        picks = protocol._mrmr_wide_picks(X, y, True, np.zeros(c, bool), 500, passes, [n, c])
        assert len(picks) == passes and all(len(p) == 500 and len(np.unique(p)) == 500 for p in picks)
        read = np.zeros(c, int)
        for p in picks[passes // 2:]:
            read[p] += 1
        assert read.min() >= 1 and read.max() - read.min() <= 1


def test_blocks_of_one_column_order_reach_every_column():
    """The passes of a table read in blocks of one random order of its columns reach every column, also when only some of the passes run (more_rows)."""
    from tabpoint._impl import protocol

    for c in (2001, 2400, 4000, 4001, 6400, 10000):
        for runs in (lambda i: True, lambda i: i % 2 == 0, lambda i: i % 8 in (0, 3, 4, 7)):
            passes, blocks = protocol._block_passes(c, 500, 8, runs)
            ran = [b for i, b in enumerate(blocks) if runs(i)]
            assert len(blocks) == passes and ran == list(range(len(ran)))
            assert all(b is None for i, b in enumerate(blocks) if not runs(i))
            order = np.random.default_rng(0).permutation(c)
            read = np.zeros(c, int)
            for b in ran:
                read[np.take(order, np.arange(b * 500, (b + 1) * 500), mode="wrap")] += 1
            assert read.min() >= 1 and read.max() - read.min() <= 1
        assert protocol._block_passes(c, 500, 8, lambda i: True)[0] == max(8, -(-c // 500))


@needs_weights
def test_the_cell_rule_reads_blocks_above_2000_columns(monkeypatch):
    """With exactly 2,000 columns a table of the cell rule is read as in version 0.5.0, bit for bit; with more columns it is read in blocks."""
    from tabpoint._impl._runtime import SETTINGS

    monkeypatch.setitem(SETTINGS, "POINT_COLUMN_CELLS", "100000")      # the cell rule at a size that a test on the CPU can afford
    rng = np.random.default_rng(9)
    X = rng.normal(size=(140, 2400)).astype(np.float32)
    y = (X[:, 7] + X[:, 1500] > 0).astype(int)

    def read(columns, **options):
        clf = TabPOINTClassifier(device="cpu", **options)
        clf._reading_override = (4, 8)
        return clf.fit(X[:130, :columns], y[:130]).predict_proba(X[130:, :columns])

    # 130 training rows, 15.4 and 18.5 columns per row. column_subsets_below_rows=1 is the reading of version 0.5.0.
    np.testing.assert_array_equal(read(2000), read(2000, column_subsets_below_rows=1))
    assert not np.array_equal(read(2400), read(2400, column_subsets_below_rows=1))


@needs_weights
def test_table_with_far_more_columns_than_rows_stays_strictly_inductive():
    """A table with over twenty times as many columns as training rows (60 x 1,280), mostly zeros, is read in chosen column subsets and on a logarithmic scale, and a row gets the same prediction alone and in a batch."""
    rng = np.random.default_rng(11)
    n, c = 68, 1280
    mask_nz = rng.random((n, c)) > 0.75
    X = np.where(mask_nz, np.exp(rng.normal(2.0, 2.2, size=(n, c))), 0.0).astype(np.float32)
    y = (np.arange(n) % 5 == 0).astype(int)
    X[:, 5] += 250.0 * y
    X[:, 333] += 180.0 * y
    clf = TabPOINTClassifier(device="cpu")
    clf._reading_override = (4, 8)
    clf.fit(X[:60], y[:60])
    proba = clf.predict_proba(X[60:])
    assert proba.shape == (8, 2) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    alone = np.vstack([clf.predict_proba(X[60 + i:61 + i]) for i in range(4)])
    np.testing.assert_allclose(alone, proba[:4], rtol=0, atol=1e-4)


@needs_weights
def test_the_new_reading_needs_twenty_times_as_many_columns_as_rows():
    """Below twenty columns per training row a wide table is read as in version 0.5.0, bit for bit; above, the reading differs."""
    rng = np.random.default_rng(5)
    c = 640
    X = rng.normal(size=(200, c)).astype(np.float32)
    y = (X[:, 7] + X[:, 400] > 0).astype(int)

    def read(rows, **options):
        clf = TabPOINTClassifier(device="cpu", **options)
        clf._reading_override = (4, 8)
        return clf.fit(X[:rows], y[:rows]).predict_proba(X[190:])

    # 60 training rows: 640 / 60 = 10.7 columns per row. column_subsets_below_rows=1 is the reading of version 0.5.0.
    np.testing.assert_array_equal(read(60), read(60, column_subsets_below_rows=1))
    # 30 training rows: 640 / 30 = 21.3 columns per row
    assert not np.array_equal(read(30), read(30, column_subsets_below_rows=1))
