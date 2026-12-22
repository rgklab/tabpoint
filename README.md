# TabPOINT

TabPOINT is a tabular foundation model for classification and regression. It is an in-context model: the pretrained network reads the
training rows of a table as its context and predicts the other rows in forward passes; nothing is trained per table. One set of weights
serves classification and regression.

This package holds the inference code and scikit-learn estimators. It is extracted from the code that produced the reported results:
a prediction of the package is the prediction of the reported protocol.

## Install

```bash
pip install git+https://github.com/rgklab/tabpoint
pip install --pre flash-attn-4        # faster attention on long tables, see "Speed options"
```

Python 3.10 or newer and PyTorch 2.10 or newer; a CUDA GPU for all but small tables. The weights are downloaded from the Hugging Face
Hub on first use (model card and license: https://huggingface.co/kingofabs/tabpoint). Access is gated: accept the conditions on the
model page and log in with `hf auth login`.

## Use

```python
from tabpoint import TabPOINTClassifier, TabPOINTRegressor

clf = TabPOINTClassifier()                                 # the released weights, at the commit pinned in the package
clf.fit(X_train, y_train)                                  # stores the training table as the context
proba = clf.predict_proba(X_test)

reg = TabPOINTRegressor().fit(X_train, y_train)
y_hat = reg.predict(X_test)
```

`X` is a pandas DataFrame or a NumPy array. Numeric, boolean, text and categorical columns and missing values are accepted as they are;
no imputation, scaling or encoding is needed; an infinite value counts as missing. `checkpoint="path/to/weights"` (a folder with
`config.json` and `model.safetensors`, or a Hugging Face repository `"account/name@revision"`) or the environment variable
`TABPOINT_CHECKPOINT` names other weights.

## What a prediction does

The protocol is fixed; it is the one behind the reported results, and it has no tuning parameters.

- Columns: numbers are standardized with the training rows' mean and deviation; every other column becomes the rank of its value among
  the training rows' values; missing values stay missing.
- Views: 8 passes over the table, each with its own transform of the numeric columns (and, after the first, its own order of every
  categorical column's codes); the predictions of the views are averaged.
- Classification with more than 10 classes: error-correcting output codes over 10-class reads.
- Tables wider than 500 columns with more than 2,000,000 cells: 8 passes over random subsets of 500 columns.
- More than 100,000 training rows: the views rotate over disjoint shards of the rows.
- Nothing is selected on rows held out of the training rows, and no test row influences another test row's prediction: the same row
  gets the same prediction alone, in any batch and in any order.

## Fast mode

```python
clf = TabPOINTClassifier(mode="fast")
```

The same weights with half the test-time views. The default mode averages 8 views of a table and runs 12 rounds of the network; a
large table (at least 30,000 training rows and 1,000,000 cells = training rows x columns, or at least 4,000,000 cells) is read with 4
views and 10 rounds, so that the cross-validation fits of a benchmark stay within its time limit. The fast mode reads every table
with 4 views (12 rounds; large tables as in the default mode) and, with more than 10 classes, 2 views per sub-task of the output
coding. Prediction time is proportional to views x rounds: the fast mode takes about half the default mode's time.

## Large tables

```python
clf = TabPOINTClassifier(large_tables="full")
```

By default a large table is read with 4 views and 10 rounds, so that the cross-validation fits of a benchmark stay within its time
limit. `large_tables="full"` reads a large table as every other table (the default mode: 8 views and 12 rounds). It is more
accurate on large tables and takes 2.4 times the computation there. Use it when time allows.

## Predictive distribution

```python
reg = TabPOINTRegressor().fit(X_train, y_train)
q = reg.predict_quantiles(X_test, quantiles=[0.05, 0.5, 0.95])     # one row per test row, one column per level
```

The point prediction of a row is a weighted mean of the training targets, and the same weights give a distribution over these targets.
`predict_quantiles` returns the quantiles of that distribution; nothing is trained for it. Its shape and its width are chosen once per
fitted table on held-out training rows: every training row is read once from the other four fifths, and the candidate with the lowest
CRPS there is kept. The first call therefore takes about six times a prediction, and later calls on the same fit reuse the choice. No
target of a row to predict is used, and a row's quantiles do not depend on the other rows. Without `quantiles` the function returns the
999 levels 0.001, 0.002, ... 0.999. It handles tables of up to 10,000 training rows. The point predictions are not changed by it:
`predict` still selects nothing on held-out rows.

## Speed options

```python
import tabpoint
tabpoint.set_speed_options(compile=True, flash_attention_from=2048)
```

`compile` runs the network's round through `torch.compile` on tables of at least 150,000 cells; `flash_attention_from` uses
FlashAttention-4 (`pip install --pre flash-attn-4`, or the package's `fast` extra) for attention calls of at least that many rows.
Both act on a GPU and leave the computation the same up to half-precision rounding. The reported results and timings were produced
with both options on. Without FlashAttention-4 the library keeps PyTorch's own attention kernel, which is slower on long tables.
`tabpoint.speed_status()` returns which path a process runs, for example `{"compile": "on", "flash_attention": "not installed"}`.

## Devices

A CUDA GPU is the intended device (`device="cuda"`, the default when one is present): the network runs in half precision there.
`device="cpu"` runs it in single precision, which is slow on all but small tables.

## Memory

The context is never reduced to fit a GPU. A forward pass holds the context and as many rows to predict as fit 16,000,000 table cells, so
that on a large table the context is computed once per view where the GPU allows. When a forward pass does not fit, the cells per pass
are halved (down to 4,000,000), then the rows to predict per pass, and the pass is repeated; predictions do not depend on these numbers
beyond half-precision rounding.

## License

- Code (this repository): [PolyForm Noncommercial License 1.0.0](LICENSE). Any noncommercial purpose is permitted, and so is any use
  by an educational institution or a public research organization.
- Weights: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0); see the model card.
- Benchmarks: any person or organization may run the code with the weights to evaluate TabPOINT on a benchmark and publish the
  results, including on public leaderboards (see `NOTICE`).
- Commercial use of the code or the weights needs a separate license: contact the RGK Lab, University of Toronto.
