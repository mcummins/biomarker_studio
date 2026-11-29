#!/usr/bin/env python3
"""Use Cronometer's daily totals to check, and partly recover, per-food values.

Cronometer still exports every nutrient *per day*.  A day's total is the sum
of what Cronometer holds for each food eaten, so across many days the totals
pin down the foods that are eaten often:

    daily total  -  (rows we already know)  =  sum over unknown foods of
                                               amount eaten x value per unit

``solve()`` fits that by robust non-negative least squares for a chosen set
of foods.  It answers "what does Cronometer have stored for my magnesium
capsules / resistant starch / fortified milk?" without the per-food export.

    .venv/bin/python -I cronometer_data/augment/diagnose.py                # gap overview
    .venv/bin/python -I cronometer_data/augment/diagnose.py "Weetabix" ... # solve named foods
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# numpy's matmul emits spurious floating-point warnings with Apple's Accelerate BLAS
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build as B
from refdb import NUTRIENTS


def _nnls_ridge(A: np.ndarray, y: np.ndarray, w: np.ndarray, prior: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """min sum w (A x - y)^2 + sum lam (x - prior)^2,  x >= 0  (small active-set solver)."""
    n = A.shape[1]
    free = np.ones(n, dtype=bool)
    x = np.zeros(n)
    sw = np.sqrt(w)[:, None]
    for _ in range(n + 1):
        idx = np.where(free)[0]
        if not len(idx):
            break
        Aw = np.vstack([A[:, idx] * sw, np.diag(np.sqrt(lam[idx]))])
        yw = np.concatenate([y * sw[:, 0], np.sqrt(lam[idx]) * prior[idx]])
        sol, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        x[:] = 0.0
        x[idx] = sol
        if (sol >= -1e-12).all():
            break
        free[idx[np.argmin(sol)]] = False
    return np.clip(x, 0.0, None)


def solve(b: "B.Build", out: pd.DataFrame, foods: List[str], days: Optional[List[str]] = None,
          ridge: float = 0.02) -> pd.DataFrame:
    """Per-unit values Cronometer appears to hold for ``foods``.

    Returns one row per (food, nutrient) with the fitted value per basis unit,
    our current estimate on the same basis, and a rough standard error.
    Basis: grams when every row of the food has a weight, else the logged
    quantity (single-unit foods), else kcal.
    """
    view = b.cron_view(out)
    V = out[NUTRIENTS].to_numpy(dtype=float)
    daily = b.daily.set_index("Day")
    if days is None:
        # days whose calories are exact (old export or printed diary) for every row
        exact = out.assign(ok=out["kcal_src"].isin(["export", "pdf"])).groupby("Day")["ok"].all()
        days = [d for d in exact.index[exact] if d in daily.index]
    day_pos = {d: k for k, d in enumerate(days)}
    in_days = out["Day"].isin(day_pos).to_numpy()

    basis, amount = {}, np.zeros(len(out))
    for f in foods:
        m = (out["Food Name"] == f).to_numpy()
        sub = out[m]
        if not len(sub):
            continue
        if sub["grams"].notna().all():
            basis[f], amount[m] = "g", sub["grams"].to_numpy()
        elif sub["unit"].nunique() == 1:
            basis[f], amount[m] = sub["unit"].iloc[0], sub["qty"].to_numpy()
        else:
            basis[f], amount[m] = "kcal", sub["kcal_known"].fillna(0).to_numpy()
    foods = [f for f in foods if f in basis]
    target = out["Food Name"].isin(foods).to_numpy()

    A = np.zeros((len(days), len(foods)))
    for j, f in enumerate(foods):
        m = (out["Food Name"] == f).to_numpy() & in_days
        for d, a in zip(out.loc[m, "Day"], amount[m]):
            A[day_pos[d], j] += a
    records = []
    for k, nut in enumerate(NUTRIENTS):
        if nut not in daily.columns:
            continue
        cron = pd.to_numeric(daily.loc[days, nut], errors="coerce").fillna(0.0).to_numpy()
        explained = np.zeros(len(days))
        m = in_days & ~target
        np.add.at(explained, [day_pos[d] for d in out.loc[m, "Day"]], view[m, k])
        y = cron - explained
        # current estimate per basis unit, as a (weak) prior
        prior = np.zeros(len(foods))
        for j, f in enumerate(foods):
            mf = (out["Food Name"] == f).to_numpy()
            tot_a = amount[mf].sum()
            prior[j] = np.nansum(view[mf, k]) / tot_a if tot_a > 0 else 0.0
        col_scale = np.sqrt((A ** 2).sum(axis=0)) + 1e-9
        lam = ridge * col_scale ** 2
        w = np.ones(len(days))
        x = prior.copy()
        for _ in range(8):                       # Huber re-weighting against outlier days
            x = _nnls_ridge(A, y, w, prior, lam)
            r = y - A @ x
            s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            w = 1.5 * s / np.maximum(np.abs(r), 1.5 * s)
        r = y - A @ x
        sigma = 1.4826 * np.median(np.abs(r - np.median(r)))
        for j, f in enumerate(foods):
            n_days = int((A[:, j] > 0).sum())
            se = sigma / col_scale[j] if n_days else np.nan
            records.append({"food": f, "nutrient": nut, "basis": basis[f], "days": n_days,
                            "fitted": x[j], "ours": prior[j], "se": se})
    return pd.DataFrame(records)


def gap_table(b: "B.Build", out: pd.DataFrame) -> pd.DataFrame:
    """Per nutrient: Cronometer's total vs what our rows explain of it."""
    view = b.cron_view(out)
    daily = b.daily.set_index("Day")
    exact = out.assign(ok=out["kcal_src"].isin(["export", "pdf"])).groupby("Day")["ok"].all()
    days = [d for d in exact.index[exact] if d in daily.index and d > "2025-12-31"]
    m = out["Day"].isin(days).to_numpy()
    df = pd.DataFrame(view[m], columns=NUTRIENTS).assign(Day=out.loc[m, "Day"].to_numpy()).groupby("Day").sum()
    V = pd.DataFrame(out.loc[m, NUTRIENTS].fillna(0).to_numpy(), columns=NUTRIENTS).assign(Day=out.loc[m, "Day"].to_numpy()).groupby("Day").sum()
    rows = []
    for nut in NUTRIENTS:
        if nut not in daily.columns:
            continue
        cron = pd.to_numeric(daily.loc[days, nut], errors="coerce").fillna(0.0)
        ours = df.loc[days, nut]
        ratio = (ours / cron.replace(0, np.nan)).dropna()
        rows.append({"nutrient": nut, "cronometer": cron.mean(), "explained": ours.mean(),
                     "median_ratio": ratio.median(), "p10": ratio.quantile(0.1), "p90": ratio.quantile(0.9),
                     "augmented": V.loc[days, nut].mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_colwidth", 60)
    b = B.Build()
    out = b.resolve()
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not names:
        print("New-period days with exact calories: Cronometer's daily mean vs what the rows explain")
        print("(explained = our rows counted the way Cronometer would; augmented = with blanks filled)")
        print(gap_table(b, out).round(2).to_string(index=False))
    else:
        res = solve(b, out, names)
        for f in names:
            sub = res[res["food"] == f]
            if not len(sub):
                print(f"\n{f}: not in the diary")
                continue
            keep = sub[(sub["fitted"] > 2 * sub["se"]) | (sub["ours"] > 0)]
            print(f"\n== {f}  (per {sub['basis'].iloc[0]}, {sub['days'].iloc[0]} days)")
            print(keep[["nutrient", "fitted", "ours", "se"]].round(4).to_string(index=False))
