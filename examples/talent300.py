"""talent300.py DATA_ROOT OUT_ROOT SEEDS [SHARD=i/n] [ONLY=a,b,c] [SPEED=compile|fused|off] [REQUIRE=1]

TALENT-300 through this package alone, once per seed: the estimator's `random_state` is the seed (tabpoint >= 0.4.1).

  DATA_ROOT   the TALENT datasets, one folder per dataset: N_{train,val,test}.npy (numeric features), C_{train,val,test}.npy
              (categorical features, optional), y_{train,val,test}.npy, info.json (task_type: binclass | multiclass | regression)
  OUT_ROOT    one folder per seed is written: OUT_ROOT/seed<N>/<dataset>.json (files with status "ok" are skipped)
  SEEDS       e.g. 0-14 or 0,3,7
  SHARD=i/n   every n-th dataset, starting at the i-th (to spread a run over n processes)
  SPEED       compile (default) = torch.compile for the trunk's round + FlashAttention-4 from 2,048 rows; off = neither.
              Both give the same predictions up to half-precision rounding.
  REQUIRE=1   stop with exit code 3 before the first dataset when a speed option that was asked for is not active on this machine
              (checked on a small synthetic table), so that a run never continues silently on another execution path

The protocol: the model is fitted on the official training partition only (the validation partition is not used), read with
mode="default" and large_tables="full" (8 views, 12 rounds on every table), and scored on the fixed test partition. Nothing is tuned
or selected. Metrics as the TALENT toolkit computes them: accuracy, F1 (binary: of class 1; multi-class: macro) and AUC (binary: of
the class-1 probability; multi-class: one-vs-rest macro over the classes present in the test labels); RMSE, MAE and R2 on the stored
target scale.

  python examples/talent300.py /data/talent results 0-14
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def part(folder, kind, name):
    f = folder / f"{kind}_{name}.npy"
    return np.load(f, allow_pickle=True) if f.exists() else None


def load(folder):
    """(train frame, test frame, y_train, y_test): float numeric columns n0.., pandas categorical columns c0.. whose categories are the
    values of the training partition (a test value outside them is a missing value)."""
    frames = {}
    for p in ("train", "test"):
        cols = {}
        n = part(folder, "N", p)
        if n is not None:
            n = np.asarray(n, dtype=np.float64).reshape(len(n), -1)
            for j in range(n.shape[1]):
                cols[f"n{j}"] = n[:, j]
        c = part(folder, "C", p)
        if c is not None:
            c = np.asarray(c, dtype=object).reshape(len(c), -1)
            for j in range(c.shape[1]):
                cols[f"c{j}"] = pd.Series(c[:, j]).map(
                    lambda s: np.nan if s is None or (isinstance(s, float) and np.isnan(s)) or str(s) in ("nan", "None", "") else str(s)).values
        frames[p] = pd.DataFrame(cols)
    for k in [k for k in frames["train"].columns if k.startswith("c")]:
        cats = sorted(set(frames["train"][k].dropna().unique()))
        for p in frames:
            frames[p][k] = pd.Categorical(frames[p][k].where(frames[p][k].isin(cats)), categories=cats)
    y = {p: np.asarray(part(folder, "y", p)).reshape(-1) for p in ("train", "test")}
    return frames["train"], frames["test"], y["train"], y["test"]


def classification_metrics(p, test, k):
    """p (rows, k) class probabilities, test = the class codes of the test rows (-1: a class that the training partition lacks)."""
    from sklearn.metrics import f1_score, roc_auc_score
    hard = p.argmax(-1)
    known = test >= 0
    out = dict(accuracy=float(np.mean(hard == test)),
               log_loss=float(-np.log(np.clip(p[known, test[known]], 1e-12, None)).mean()) if known.any() else None, f1=None, auc_talent=None)
    try:
        if k == 2:
            out["f1"] = float(f1_score(test, hard, average="binary", pos_label=1, zero_division=0))
            if len(np.unique(test)) == 2:
                out["auc_talent"] = float(roc_auc_score(test, p[:, 1]))
        else:
            out["f1"] = float(f1_score(test, hard, average="macro"))
            present = np.unique(test)
            if len(present) >= 2:
                scores = np.column_stack((p, np.zeros(len(p)))) if (test < 0).any() else p
                columns = [int(c) if c >= 0 else p.shape[1] for c in present]
                onehot = np.stack([test == c for c in present], 1).astype(int)
                out["auc_talent"] = float(roc_auc_score(onehot, scores[:, columns], average="macro"))
    except ValueError:
        pass
    return out


def regression_metrics(pred, truth):
    err = np.asarray(pred, np.float64) - np.asarray(truth, np.float64)
    sst = float(((truth - truth.mean()) ** 2).sum())
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))), r2=float(1.0 - (err ** 2).sum() / sst) if sst > 0 else None)


def seeds_of(text):
    out = []
    for piece in text.split(","):
        a, _, b = piece.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    root, out_root, seeds = Path(sys.argv[1]), Path(sys.argv[2]), seeds_of(sys.argv[3])
    options = dict(a.split("=", 1) for a in sys.argv[4:])
    names = sorted(f.name for f in root.iterdir() if (f / "info.json").exists())
    if "ONLY" in options:
        names = [n for n in options["ONLY"].split(",") if n in names]
    elif "SHARD" in options:
        i, n = (int(v) for v in options["SHARD"].split("/"))
        names = names[i::n]
    import torch
    import tabpoint
    from tabpoint import TabPOINTClassifier, TabPOINTRegressor
    speed = options.get("SPEED", "compile")
    if speed == "compile":      # torch.compile for the trunk's round + FlashAttention-4 from 2,048 rows
        tabpoint.set_speed_options(compile=True, flash_attention_from=2048, fused_kernels=False)
    elif speed == "fused":
        tabpoint.set_speed_options(compile=True, flash_attention_from=2048)
    print(f"tabpoint {tabpoint.__version__} | torch {torch.__version__} | {len(names)} datasets | seeds {seeds} | speed {speed}: {tabpoint.speed_status()}", flush=True)
    if options.get("REQUIRE") == "1" and speed != "off":
        rng = np.random.default_rng(0)      # a synthetic table long enough for both options to act: 3,000 context rows, 60 columns
        x = pd.DataFrame(rng.normal(size=(3500, 60)), columns=[f"n{j}" for j in range(60)])
        TabPOINTRegressor(mode="default", large_tables="full").fit(x[:3000], x[:3000].sum(1).values).predict(x[3000:])
        status = tabpoint.speed_status()
        print(f"speed options after a prediction on a synthetic table: {status}", flush=True)
        wanted = ("compile", "flash_attention") + (("fused_kernels",) if speed == "fused" else ())
        if any(status[k] != "on" for k in wanted):
            print("REQUIRE=1: a speed option that was asked for is not active here; nothing was evaluated", flush=True)
            sys.exit(3)
    failed_in_a_row = 0
    for name in names:
        info = json.load(open(root / name / "info.json"))
        task = info["task_type"]
        train, test, y_train, y_test = load(root / name)
        for seed in seeds:
            target = out_root / f"seed{seed}" / f"{name}.json"
            if target.exists() and json.load(open(target)).get("status") == "ok":
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            entry = dict(dataset=name, task="regression" if task == "regression" else "classification", task_type=task, seed=seed,
                         n_train=len(train), n_test=len(test), n_features=train.shape[1], package=tabpoint.__version__,
                         model=f"tabpoint {tabpoint.__version__} mode=default large_tables=full random_state={seed}")
            began = time.monotonic()
            try:
                if task == "regression":
                    model = TabPOINTRegressor(mode="default", large_tables="full", random_state=seed).fit(train, np.asarray(y_train, np.float64))
                    entry.update(regression_metrics(model.predict(test), np.asarray(y_test, np.float64)))
                else:
                    classes = np.unique(y_train)
                    codes = np.searchsorted(classes, y_train)
                    at = np.searchsorted(classes, y_test); at[at == len(classes)] = 0
                    test_codes = np.where(classes[at] == y_test, at, -1)
                    model = TabPOINTClassifier(mode="default", large_tables="full", random_state=seed).fit(train, codes)
                    proba = np.asarray(model.predict_proba(test), np.float64)
                    full = np.zeros((len(test), len(classes)))
                    full[:, np.asarray(model.classes_, np.int64)] = proba
                    entry.update(n_classes=int(len(classes)), **classification_metrics(full, test_codes, len(classes)))
                entry["status"] = "ok"
            except Exception as error:      # one failed dataset must not end the shard
                entry.update(status="error: " + repr(error)[:300])
            entry["seconds"] = time.monotonic() - began
            if torch.cuda.is_available():
                entry["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
                torch.cuda.reset_peak_memory_stats()
            tmp = target.with_suffix(".tmp")
            json.dump(entry, open(tmp, "w"), indent=1)
            os.replace(tmp, target)
            shown = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in entry.items() if k in ("accuracy", "log_loss", "rmse", "status")}
            print(f"{name[:44]:44s} seed {seed:2d} {task[:5]:5s} {entry['seconds']:6.0f} s  {shown}", flush=True)
            failed_in_a_row = 0 if entry["status"] == "ok" else failed_in_a_row + 1
            if failed_in_a_row >= 3:      # three failures in a row are the environment, not a dataset
                print("three records in a row failed: stopping", flush=True)
                sys.exit(4)


if __name__ == "__main__":
    main()
