# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Real data from CSV or ARFF files (standard library and NumPy only; nothing is downloaded)
    load_prices       : one or several price columns -> (dates, prices); rows with a missing price are dropped
    log_returns       : ln(S_t/S_{t-1})
    load_transactions : numeric features and a 0/1 label (1 = fraud), for example the public credit-card data set
                        https://www.openml.org/d/1597 (284807 transactions, 492 frauds, 150 MB)
    split_transactions: training set of normal transactions only, and a test set with the frauds (no overlap)
lines that start with # (or %, ARFF) are comments
"""
import csv
import re
from array import array
import numpy as np

def _stream(path):
    """header, then the rows one by one, of a CSV file or of an ARFF file (@attribute lines, then @data)"""
    with open(path, newline='', encoding='utf-8-sig') as f:
        lines = (line for line in f if line.strip() and line[0] not in '#%')
        first = next(lines, '')
        if first.lstrip().lower().startswith(('@relation', '@attribute')):
            header = []
            while not first.strip().lower().startswith('@data'):
                if first.strip().lower().startswith('@attribute'):
                    rest = first.strip()[len('@attribute'):].strip()
                    quote = rest[0] if rest[0] in '\'"' else None
                    header.append(rest[1:].split(quote)[0] if quote else rest.split()[0])
                first = next(lines, '@data')
        else:
            header = [h.strip() for h in next(csv.reader([first]), [])]
        yield header
        yield from csv.reader(lines)

def _rows(path):
    stream = _stream(path)
    header, rows = next(stream), list(stream)
    if not rows:
        raise ValueError("the file needs a header and at least one row")
    return header, rows

def _number(text):
    try:
        value = float(text.strip().strip('\'"'))
    except ValueError:
        return np.nan
    return value if np.isfinite(value) else np.nan

def load_prices(path, columns, date='Date'):
    """(dates, prices): prices of shape (rows,) for one column name, (rows, columns) for a list; in the order of the dates
    when they are written year first"""
    header, rows = _rows(path)
    names = [columns] if isinstance(columns, str) else list(columns)
    missing = [c for c in names + [date] if c not in header]
    if missing:
        raise ValueError(f"unknown columns {missing}: the file has {header}")
    prices = np.array([[_number(r[header.index(c)]) if len(r) > header.index(c) else np.nan for c in names] for r in rows])
    dates = np.array([r[header.index(date)] for r in rows])
    keep = np.all(prices > 0, axis=1)
    dates, prices = dates[keep], prices[keep]
    if len(dates) and all(d[:4].isdigit() for d in dates):
        # Updated on Wednesday Dec 23, 2026: by the numbers of the date (2024-10-1 came before 2024-2-1)
        numbers = [tuple(int(x) for x in re.findall(r'\d+', d)) for d in dates]
        order = sorted(range(len(dates)), key=lambda i: numbers[i])
        dates, prices = dates[order], prices[order]
    return dates, prices[:, 0] if isinstance(columns, str) else prices

def log_returns(prices):
    return np.diff(np.log(np.asarray(prices, dtype=float)), axis=0)

def load_transactions(path, label='Class', features=None, max_rows=None, seed=0):
    """(X, y, feature names): numeric columns (default: all but the label); max_rows: random subset that keeps every
    positive label (the share of frauds is then larger than in the file)"""
    stream = _stream(path)
    header = next(stream)
    if label not in header:
        raise ValueError(f"unknown label {label!r}: the file has {header}")
    names = [h for h in header if h != label] if features is None else list(features)
    index = [header.index(h) for h in names] + [header.index(label)]
    # Updated on Tuesday Dec 22, 2026: the rows are converted while the file is read (8 bytes per number)
    table = array('d')
    for row in stream:
        table.extend(_number(row[i]) if i < len(row) else np.nan for i in index)
    table = np.frombuffer(table, dtype=float).reshape(-1, len(index)) if len(table) else np.empty((0, len(index)))
    if len(table) == 0:
        raise ValueError("the file needs a header and at least one row")
    X, y = table[:, :-1], table[:, -1]
    numeric = ~np.all(np.isnan(X), axis=0)
    X, names = X[:, numeric], [h for h, k in zip(names, numeric) if k]
    keep = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X, y = X[keep], (y[keep] > 0).astype(int)
    if max_rows is not None and len(X) > max_rows:
        normal, fraud = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        chosen = np.random.default_rng(seed).choice(normal, max(max_rows - len(fraud), 0), replace=False)
        order = np.sort(np.concatenate([chosen, fraud]))
        X, y = X[order], y[order]
    return X, y, names

def split_transactions(X, y, train=0.5, seed=0):
    """(X_train, X_test, y_test): a fraction of the normal transactions for the training, everything else for the test"""
    X, y = np.asarray(X), np.asarray(y)
    normal = np.random.default_rng(seed).permutation(np.flatnonzero(y == 0))
    first = normal[:int(train*len(normal))]
    rest = np.setdiff1d(np.arange(len(y)), first)
    return X[first], X[rest], y[rest]
