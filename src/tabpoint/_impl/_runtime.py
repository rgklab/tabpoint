"""Fixed settings of the released prediction protocol, and the package's logger.

The internal modules read their options from SETTINGS (never from the process environment), so a prediction does not depend on the
caller's shell. The values below are the protocol the reported numbers were produced with; `tabpoint.set_speed_options` changes the
execution options, which leave the computation the same up to half-precision rounding.
"""
import logging

_logger = logging.getLogger("tabpoint")

SETTINGS = {
    "POINT_EVAL_DEPTH": "48",            # applications of the shared blocks at prediction time
    "POINT_VIEWS_REG": "8",              # test-time views (classification takes the estimator's `views` argument: 8)
    "POINT_CAT": "perm",                 # every view after the first reads its own random order of each categorical column's codes
    "POINT_ECOC_TASKS": "min",           # more than 10 classes: error-correcting output codes with the smaller number of sub-tasks
    "POINT_ONEPASS_CELLS": "16000000",   # the trunk runs once per 16,000,000 table cells (halved down to 4,000,000 when a forward does not fit the GPU)
    "POINT_COLUMN_CELLS": "2000000",     # tables wider than 500 columns and above this many cells are read in column subsets
    "POINT_ROTATE_ROWS": "1000000",      # more than 100,000 training rows: the views rotate over disjoint shards of the rows
    "POINT_SELECT": "none",              # no step selects anything on rows held out of the training rows
    "POINT_COMPILE": "",                 # speed option: torch.compile for the trunk's round (off)
    "POINT_FA4_TOKENS": "0",             # speed option: FlashAttention-4 for long column-attention calls (off)
    "POINT_FAST_TRITON": "1",            # with the compile option on: the trunk runs through fused Triton kernels ("0": torch.compile's round)
    "POINT_SEED": "0",                   # the estimator's random_state; 0 = the draws of the reported results
    "POINT_COLUMN_RATIO": "20",          # tables wider than 500 columns with at least this many times as many columns as training rows:
    "POINT_WIDE_MODE": "hyb_mrmr",       #   column subsets whatever the size, half of them chosen on the training rows, and
    "POINT_SPARSE_ROBUST": "1",          #   a column that is mostly one value is read on a logarithmic scale, a column whose
    #                                      interquartile range is zero is scaled by its 10th to 90th percentile range
    "POINT_SPARSE_ROWS": "400",          # fewer training rows than this: the reading of sparse columns applies to every table
}


def _log(message=""):
    _logger.debug("%s", message)


def seeded(base):
    """The seed of one random draw of the predictor. With random_state 0 it is `base` itself, so every draw is the one of the reported
    results. With random_state N > 0 the two numbers 1,000,003 and N are appended to the seed sequence of the generator, so that every
    draw changes with N: the sign flips, the class orders and the category orders of the views after the first, the row and column
    subsets of tables that are read in parts, and the code book of tables with more than 10 classes."""
    state = int(SETTINGS.get("POINT_SEED", "0") or 0)
    if not state:
        return base
    return ([int(v) for v in base] if isinstance(base, (list, tuple)) else [int(base)]) + [1_000_003, state]
