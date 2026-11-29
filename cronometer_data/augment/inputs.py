"""Stage 1: read the Cronometer exports and work out, for every diary row,
its quantity, unit, weight in grams and energy.

Inputs (all under ``cronometer_data/``):

    servings.csv                      current export: Day, Time, Group, Food Name, Amount, Category
    original_detailed/servings.csv    2025 export with all 52 nutrient columns
    dailysummary.csv                  daily totals (every nutrient)
    recent_diary/*.pdf                printed diary: per-food kcal + gram weights

Nothing here estimates anything from outside sources; it only lines up
what Cronometer itself has told us.
"""
from __future__ import annotations

import glob
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling modules, even under `python -I`
import pdf_diary
from refdb import NUTRIENTS

HERE = os.path.dirname(os.path.abspath(__file__))
CRONO_DIR = os.path.dirname(HERE)
SERVINGS_CSV = os.path.join(CRONO_DIR, "servings.csv")
OLD_SERVINGS_CSV = os.path.join(CRONO_DIR, "original_detailed", "servings.csv")
DAILY_CSV = os.path.join(CRONO_DIR, "dailysummary.csv")
PDF_GLOB = os.path.join(CRONO_DIR, "recent_diary", "*.pdf")

KEY_COLS = ["Day", "Time", "Group", "Food Name", "Amount"]
_AMOUNT = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(.*)$")


def split_amount(amount: str) -> Tuple[float, str]:
    """'1.00 x 2.0 tsp' -> (1.0, 'x 2.0 tsp');  '75.00 g' -> (75.0, 'g')."""
    m = _AMOUNT.match(str(amount).strip())
    if not m:
        return np.nan, str(amount).strip()
    return float(m.group(1)), m.group(2).strip()


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def _bag(text: str) -> str:
    return "".join(sorted(re.findall(r"[a-z0-9]+", str(text).lower())))


def load_servings() -> pd.DataFrame:
    df = pd.read_csv(SERVINGS_CSV, dtype=str, keep_default_na=False)
    df["row"] = np.arange(len(df))
    qu = df["Amount"].map(split_amount)
    df["qty"] = [q for q, _ in qu]
    df["unit"] = [u for _, u in qu]
    return df


def load_old() -> pd.DataFrame:
    df = pd.read_csv(OLD_SERVINGS_CSV)
    for c in ("Time", "Group", "Food Name", "Amount", "Category"):
        df[c] = df[c].fillna("").astype(str)
    qu = df["Amount"].map(split_amount)
    df["qty"] = [q for q, _ in qu]
    df["unit"] = [u for _, u in qu]
    for c in NUTRIENTS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_daily() -> pd.DataFrame:
    df = pd.read_csv(DAILY_CSV)
    df = df[pd.to_numeric(df["Energy (kcal)"], errors="coerce").notna()].copy()
    return df.rename(columns={"Date": "Day"}).reset_index(drop=True)


def align_old(new: pd.DataFrame, old: pd.DataFrame) -> pd.Series:
    """For each row of the current export, the matching row of the old
    detailed export (or -1).  Cronometer renames foods and units over time
    ('Guacamole' -> 'Avocado Dip'), so rows are paired per day and meal:
    first on identical name+amount, then on quantity+time."""
    match = pd.Series(-1, index=new.index, dtype=int)
    old_groups = {k: list(v) for k, v in old.groupby(["Day", "Group"]).groups.items()}
    for (day, grp), idx in new.groupby(["Day", "Group"]).groups.items():
        pool = list(old_groups.get((day, grp), []))
        if not pool:
            continue
        todo = list(idx)
        for test in (
            lambda n, o: n["Food Name"] == o["Food Name"] and n["Amount"] == o["Amount"],
            lambda n, o: n["Food Name"] == o["Food Name"] and abs(n["qty"] - o["qty"]) < 1e-6,
            lambda n, o: abs(n["qty"] - o["qty"]) < 1e-6 and n["Time"] == o["Time"],
        ):
            rest = []
            for i in todo:
                hit = next((j for j in pool if test(new.loc[i], old.loc[j])), None)
                if hit is None:
                    rest.append(i)
                else:
                    match[i] = hit
                    pool.remove(hit)
            todo = rest
    return match


def attach_pdf(new: pd.DataFrame) -> Tuple[pd.DataFrame, pdf_diary.ParsedDiary]:
    """Add pdf_kcal and pdf_g (grams per one unit) from the printed diaries."""
    parsed = pdf_diary.parse_many(sorted(glob.glob(PDF_GLOB)))
    new = new.copy()
    new["pdf_kcal"] = np.nan
    new["pdf_g"] = np.nan
    by_key: Dict[Tuple[str, str], List[dict]] = {}
    for e in parsed.entries:
        by_key.setdefault((e["day"], e["group"]), []).append(e)
    unmatched = 0
    for (day, grp), idx in new.groupby(["Day", "Group"]).groups.items():
        pool = list(by_key.get((day, grp), []))
        if not pool:
            continue
        for keyf in (_squash, _bag):
            for i in idx:
                if not np.isnan(new.at[i, "pdf_kcal"]):
                    continue
                name, qty = keyf(new.at[i, "Food Name"]), new.at[i, "qty"]
                hit = next((e for e in pool if keyf(e["name"]) == name
                            and (e["qty"] is None or abs(e["qty"] - qty) < 0.006)), None)
                if hit is not None:
                    pool.remove(hit)
                    new.at[i, "pdf_kcal"] = hit["kcal"]
                    if hit["grams"] is not None:
                        new.at[i, "pdf_g"] = hit["grams"]
        unmatched += sum(1 for i in idx if np.isnan(new.at[i, "pdf_kcal"]))
    parsed.problems.append(f"{unmatched} CSV rows on PDF-covered meals had no PDF match") if unmatched else None
    return new, parsed


def measure_rows(new: pd.DataFrame, old: pd.DataFrame, old_match: pd.Series) -> pd.DataFrame:
    """Add grams / kcal per row with a note of where each came from.

    kcal_src:  export  - the old detailed export (same diary row)
               pdf     - printed diary
               unit    - same food + unit seen elsewhere (kcal per unit x qty)
               grams   - same food seen elsewhere in another unit, via weight
               (blank) - unknown; filled later from the food's nutrient profile
    """
    new = new.copy()
    has_old = old_match >= 0
    new["old_row"] = old_match
    new["kcal"] = np.nan
    new["kcal_src"] = ""
    ok = has_old.to_numpy()
    new.loc[ok, "kcal"] = old.loc[old_match[ok].to_numpy(), "Energy (kcal)"].fillna(0.0).to_numpy()
    new.loc[ok, "kcal_src"] = "export"
    use_pdf = new["kcal_src"].eq("") & new["pdf_kcal"].notna()
    new.loc[use_pdf, "kcal"] = new.loc[use_pdf, "pdf_kcal"]
    new.loc[use_pdf, "kcal_src"] = "pdf"

    # grams per unit, learned per (food, unit) from the PDFs
    g_unit = new[new["pdf_g"].notna()].groupby(["Food Name", "unit"])["pdf_g"].median().to_dict()
    def grams_per_unit(food, unit):
        if unit == "g":
            return 1.0
        return g_unit.get((food, unit), np.nan)
    new["g_per_unit"] = [grams_per_unit(f, u) for f, u in zip(new["Food Name"], new["unit"])]
    new["grams"] = new["g_per_unit"] * new["qty"]

    known = new[new["kcal"].notna() & (new["qty"] > 0)]
    kcal_unit = (known.groupby(["Food Name", "unit"])["kcal"].sum() / known.groupby(["Food Name", "unit"])["qty"].sum()).to_dict()
    kg = known[known["grams"].notna() & (known["grams"] > 0)]
    kcal_gram = (kg.groupby("Food Name")["kcal"].sum() / kg.groupby("Food Name")["grams"].sum()).to_dict()
    for i in new.index[new["kcal"].isna()]:
        f, u, q, g = new.at[i, "Food Name"], new.at[i, "unit"], new.at[i, "qty"], new.at[i, "grams"]
        if (f, u) in kcal_unit:
            new.at[i, "kcal"], new.at[i, "kcal_src"] = kcal_unit[(f, u)] * q, "unit"
        elif f in kcal_gram and not np.isnan(g):
            new.at[i, "kcal"], new.at[i, "kcal_src"] = kcal_gram[f] * g, "grams"
    return new


def load_all():
    new = load_servings()
    old = load_old()
    daily = load_daily()
    old_match = align_old(new, old)
    new, parsed = attach_pdf(new)
    rows = measure_rows(new, old, old_match)
    return rows, old, daily, parsed


if __name__ == "__main__":
    rows, old, daily, parsed = load_all()
    print(f"rows: {len(rows)}  days: {rows['Day'].nunique()}  foods: {rows['Food Name'].nunique()}")
    print(f"matched to old detailed export: {(rows['old_row'] >= 0).sum()}")
    print("kcal source:", rows["kcal_src"].replace("", "(unknown)").value_counts().to_dict())
    print(f"grams known: {rows['grams'].notna().sum()}")
    print(f"PDF days loaded: {len({e['day'] for e in parsed.entries})}; still 'Loading...': "
          f"{len(set(parsed.unloaded_days) & set(rows['Day']))} logged days")
    for p in parsed.problems:
        print("  !", p)
    day = rows.groupby("Day")["kcal"].sum().to_frame("rows_kcal").join(daily.set_index("Day")["Energy (kcal)"])
    day["gap"] = day["Energy (kcal)"] - day["rows_kcal"]
    print("days where row kcal sums to the daily total (within 1 kcal):", int((day["gap"].abs() < 1).sum()), "of", len(day))
