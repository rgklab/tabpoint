# TabPOINT

TabPOINT is a tabular foundation model for classification and regression. It is an in-context model: the pretrained network reads the
training rows of a table as its context and predicts the other rows in forward passes; nothing is trained per table. One set of weights
serves classification and regression.

Authors: Qiuhao Zeng, Jerry Huang, Younwoo Choi and Rahul G. Krishnan (RGK Lab, University of Toronto).

This package holds the inference code and scikit-learn estimators. It is extracted from the code that produced the reported results:
a prediction of the package is the prediction of the reported protocol.

## Leaderboards

Standings on the public leaderboards that list TabPOINT, taken from the data that their maintainers publish (read on 2026-12-30).

| Benchmark | Leaderboard | Standing |
|---|---|---|
| [TALENT](https://huggingface.co/spaces/LAMDA-Tabular/TALENT-leaderboard) (300 datasets) | all tasks | 1st of 55 |
| | binary classification | 1st of 64 |
| | multi-class classification | 1st of 64 |
| | regression | 2nd of 58 |
| [TabArena](https://tabarena.ai/) | models | 1st of 108 |
| | models and systems | 1st of 123 |
| [BeyondArena](https://tabarena.ai/) | models | 2nd of 43 |
| [MulTaBench](https://huggingface.co/spaces/multabench/leaderboard) | all 27 leaderboards | 1st on each |
| [RamanBench](https://huggingface.co/spaces/HTW-KI-Werkstatt/RamanBench) | models, all tasks | 1st of 86 |
| | models, classification | 1st of 83 |
| | models, regression | 5th of 78 |
| [ScoringBench](https://scoringbench.com) | CRPS | 2nd of 73 |
| | RMSE | 1st of 73 |

These entries were submitted before 2026-12-28 (see "Use" for their weights). An update of the TabArena and BeyondArena entry with the
final release weights is under review at https://github.com/autogluon/tabarena/pull/849.

## Install

```bash
pip install git+https://github.com/rgklab/tabpoint
pip install flash-attn-4==4.0.0b44   # faster attention on long tables, see "Speed options"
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

From version 0.5.0 the package pins the final release weights. The benchmark entries submitted before 2026-12-28 used the revision
`a1086a03f8cad284b420938a80de3176525696c0` of the same repository.
`checkpoint="kingofabs/tabpoint@a1086a03f8cad284b420938a80de3176525696c0"` loads these weights in every version.

Version 0.6.2 changes the reading of a table with far more columns than training rows, of a table with more than 2,000 columns that
is read in column subsets, and of a sparse column in a table of the first kind or with fewer than 400 training rows. The list below
has the rules. The weights are unchanged, and every other table is read as in version 0.5.0.

## What a prediction does

The protocol is fixed; it is the one behind the reported results, and it has no tuning parameters.

- Columns: numbers are standardized with the training rows' mean and deviation; every other column becomes the rank of its value among
  the training rows' values; missing values stay missing.
- Views: 8 passes over the table, each with its own transform of the numeric columns (and, after the first, its own order of every
  categorical column's codes); the predictions of the views are averaged, for regression after a fifth of them, rounded down, is left
  out at each end.
- Classification with more than 10 classes: error-correcting output codes over 10-class reads.
- Tables wider than 500 columns with more than 2,000,000 cells: 8 passes over random subsets of 500 columns. With more than 2,000
  columns the subsets are blocks of one random order of the columns, and a table with more than 4,000 columns gets one pass per 500
  columns, so that every column is read.
- Tables wider than 500 columns with at least twenty times as many columns as training rows: passes over subsets of 500 columns,
  whatever the size of the table. Half of the subsets are chosen on the training rows, by the F statistic of each column against the
  target on its values and on its ranks, with a column that repeats an already chosen one held back. They differ from one another by
  a small random perturbation of the score. The other half are blocks of a random order of the columns, as many as it takes to read
  every column: 4 of each kind up to 2,000 columns, which makes the 8 passes of every other table, and one of each kind per 500
  columns above.
- The tables of the line above, and tables with fewer than 400 training rows: in the passes that read a column as it is or on a robust
  scale, a column that holds its smallest value in at least 45% of the training rows, and whose range is at least eight times the median
  distance from that value among the rows above it, is read on a logarithmic scale. In the passes on a robust scale, a column whose
  interquartile range is zero is scaled by the range between its 10th and 90th percentiles.
- More than 100,000 training rows: the views rotate over disjoint shards of the rows.
- Nothing is selected on rows held out of the training rows, and no test row influences another test row's prediction: the same row
  gets the same prediction alone, in any batch and in any order.

## Seeds

The random draws of a prediction are fixed, so two runs give the same result. `random_state=N` gives another set of draws for the same
reading; the default 0 is the set of the reported results.

```python
clf = TabPOINTClassifier(large_tables="full", random_state=3)
```

Every draw comes from a NumPy generator with a fixed seed sequence:

- the views after the first: `[43, rows, columns, view]` for the sign flips of the numeric columns, `[47, rows, columns, view]` for the
  order of the classes and `[53, rows, columns, view, column]` for the order of a categorical column's codes, where `rows` and `columns`
  are those of the training table; the first view reads the table as it is;
- more than 10 classes: the code book is the best of 50 random books from the generator with seed `43`;
- tables read in parts: seeds `43`, `43 + i` and `47`, `47 + i` for the column and row subsets, and for the column subsets of a
  wide table that are chosen on the training rows, seed `47` for the rows of the redundancy statistic and `[143, rows, columns, i]` for
  the perturbation of the score.

With `random_state=N > 0` the two numbers `1000003` and `N` are appended to each of these seed sequences. The weights and the reading
stay the same, so runs with different `N` show the spread of a result over the predictor's own randomness (the seeds of a benchmark).

[`examples/talent300.py`](examples/talent300.py) runs the 300 datasets of the TALENT benchmark with this argument, one run per seed
(`python examples/talent300.py DATA_ROOT OUT_ROOT 0-14`), and writes the benchmark's metrics for every dataset and seed.

## Large tables

```python
clf = TabPOINTClassifier(large_tables="full")
```

A table is read with 8 views and 12 rounds of the network. By default a large table (at least 30,000 training rows and 1,000,000
cells = training rows x columns, or at least 4,000,000 cells) is read with 4 views and 10 rounds, so that the cross-validation fits
of a benchmark stay within its time limit. `large_tables="full"` reads a large table as every other table (8 views and 12 rounds).
It is more accurate on large tables and takes 2.4 times the computation there. Use it when time allows.

```python
clf = TabPOINTClassifier(large_tables="full", more_rows=True)
```

A pass over the table reads at most 4,000,000 cells of the training rows, so a pass over a table with 500 columns reads 8,000 rows.
`more_rows=True` reads more rows per pass when one pass can not hold the table. The rule looks at the size of the table alone:

- up to 500,000 training rows: 16,000,000 cells per pass, in the passes whose view applies the identity or the power transform
  (4 of the 8 passes of `large_tables="full"`);
- more than 500,000 training rows: 8,000,000 cells per pass in 4 passes, where a pass then reads at least 1.5 times the rows; tables
  read in column subsets stay as they are;
- a table read in blocks of its columns gets as many of these passes as it takes to read every column;
- a table that one pass holds, and a pass that is already near the cap of 100,000 rows, are not changed.

It is more accurate on tables with many columns and many rows. A pass of 16,000,000 cells needs up to 72 GB of GPU memory, and with
many rows to predict the prediction takes up to twice the time. Use it when time and memory allow.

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

`compile` runs the trunk through fused Triton kernels on tables of every size (`fused_kernels=False` runs the network's round through
`torch.compile` on tables of at least 150,000 cells instead); `flash_attention_from` uses FlashAttention-4
(`pip install flash-attn-4==4.0.0b44`, the tested release, or the package's `fast` extra) for attention calls of at least that many rows.
The options act on a GPU and leave the computation the same up to half-precision rounding. The reported results were produced with
`compile` and FlashAttention-4 on the `torch.compile` path; the fused kernels are faster (on an H100, a full MulTaBench run takes 0.71
of the time, and tables above 3,000,000 cells about half) and need less memory on a small card. Without FlashAttention-4 the library
keeps PyTorch's own attention kernel, which is slower on long tables. `tabpoint.speed_status()` returns which path a process runs, for
example `{"compile": "on", "flash_attention": "not installed", "fused_kernels": "on"}`.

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
