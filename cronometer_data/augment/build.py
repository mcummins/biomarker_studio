#!/usr/bin/env python3
"""Fill in the per-food nutrients Cronometer no longer exports.

    .venv/bin/python -I cronometer_data/augment/build.py

Reads the current servings export, the 2025 detailed export, the printed
diary PDFs and the daily summary, and writes to ``augment/output/``:

    servings_augmented.csv   one row per diary entry, all 52 nutrient columns
                             (same layout as the old detailed export) plus
                             where each row's numbers came from, and choline
                             and iodine, which Cronometer never exported
    daily_augmented.csv      per-day totals of the augmented rows
    daily_comparison.csv     augmented vs Cronometer's own daily totals
    food_resolution.csv      one row per food: how it was resolved - the
                             to-do list for improving coverage
    report.md                coverage and accuracy summary

How a row gets its numbers, best source first:

  1. cronometer   the old detailed export has this food: copy / scale it
  2. recipe       rebuilt from ingredients (data/recipes.yaml)
  3. label        label values typed into data/labels.csv (supplements etc.)
  4. reference    a matching food from the public composition tables
                  (data/food_map.csv says which), scaled to the calories
                  Cronometer shows for the row
  ... and blanks left by 1-3 are filled from 4 where a match is mapped.

See README.md for the full method and how to re-run after a new export.
"""
from __future__ import annotations

import csv
import math
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import warnings

import numpy as np
import pandas as pd

# numpy's matmul emits spurious floating-point warnings with Apple's Accelerate BLAS
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling modules, even under `python -I`
import inputs
import refdb
from refdb import AMINO, EXTRA, NUTRIENTS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output")
FOOD_MAP_CSV = os.path.join(DATA, "food_map.csv")
LABELS_CSV = os.path.join(DATA, "labels.csv")
RECIPES_YAML = os.path.join(DATA, "recipes.yaml")
ALIASES_CSV = os.path.join(DATA, "aliases.csv")

E, P, C, F = "Energy (kcal)", "Protein (g)", "Carbs (g)", "Fat (g)"
FIBER, NET, ALC = "Fiber (g)", "Net Carbs (g)", "Alcohol (g)"
FAT_KIDS = ["Saturated (g)", "Monounsaturated (g)", "Polyunsaturated (g)", "Trans-Fats (g)", "Omega-3 (g)", "Omega-6 (g)"]
CARB_KIDS = ["Sugars (g)", "Starch (g)", "Added Sugars (g)", FIBER]
COMPLETE_AT = 45          # filled columns (of 52) for a Cronometer record to count as complete
# What a European nutrition label gives Cronometer for a branded food.
LABEL_PANEL = [E, P, C, F, NET, "Saturated (g)", "Sugars (g)", FIBER, "Sodium (mg)"]
# Brand names that also start food names in the USDA tables (so the automatic
# "is this a brand?" test would miss them).
BRANDS_IN_REFERENCE = {"heinz", "kellogg's", "kellogg’s", "nabisco", "hostess", "reese's", "arby's", "lay's",
                       "mcdonald's australia", "starbucks", "tim horton's", "panda express", "chobani", "fage",
                       "danone", "yoplait", "nestle", "cadbury", "kind", "kind nut bar", "trader joe's",
                       "kirkland signature", "president's choice", "wegman's", "heb", "nutella", "guinness",
                       "now", "always", "macro", "deep", "press", "regina", "epic", "naked", "bounce", "mush",
                       "wonderful", "emerald", "deluxe", "sorrento", "parma", "olympus", "vigo", "manhattan"}
IDX = {n: i for i, n in enumerate(NUTRIENTS)}
NAN = np.full(len(NUTRIENTS), np.nan)
# Choline and iodine ride alongside the 52 Cronometer columns (see refdb.EXTRA and Build.extras).
XNAN = np.full(len(EXTRA), np.nan)
EXTRA_FROM = [c.rsplit(" (", 1)[0] + " from" for c in EXTRA]          # "Choline from", "Iodine from"


def vec(series_or_dict) -> np.ndarray:
    return np.array([float(series_or_dict.get(n, np.nan)) if series_or_dict.get(n, None) is not None else np.nan
                     for n in NUTRIENTS], dtype=float)


def g(v: np.ndarray, name: str) -> float:
    return float(v[IDX[name]])


# --- combining vectors --------------------------------------------------------

MAX_IMPLIED_G = 800.0      # most reference food one entry may stand for when its weight is unknown


def implied_grams(kcal: float, ref_kcal_100g: float, grams: Optional[float]) -> Tuple[float, bool]:
    """How much of a reference food an entry stands for, by calories.

    Scaling by calories goes badly wrong when the match is the wrong kind of
    food (a 570 kcal pizza matched to fresh basil would be 2.5 kg of basil),
    so the answer is kept within 0.4-2.5x of the entry's real weight when
    that is known, and under 800 g otherwise.  Returns (grams, was_limited)."""
    eff = kcal / ref_kcal_100g * 100.0
    if grams is not None and not np.isnan(grams) and grams > 0:
        lim = float(np.clip(eff, 0.4 * grams, 2.5 * grams))
    else:
        lim = min(eff, MAX_IMPLIED_G)
    return lim, abs(lim - eff) > 1e-9


def fill_from(base: np.ndarray, donor: np.ndarray, base_grams: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """Fill the blanks of ``base`` from ``donor`` (any scale).

    The donor is rescaled to the base by energy (or by weight for
    near-zero-calorie foods).  Fatty-acid classes follow the base's fat,
    amino acids its protein and sugars/starch/fibre its carbohydrate, so a
    label that says "10 g fat" gets a fatty-acid split that adds up to 10 g.
    Returns the filled vector and how many cells were filled.
    """
    out = base.copy()
    bk, dk = g(base, E), g(donor, E)
    if not np.isnan(bk) and not np.isnan(dk) and dk >= 15 and bk >= 5:
        scale = implied_grams(bk, dk, base_grams)[0] / 100.0
    elif base_grams is not None and not np.isnan(base_grams):
        scale = base_grams / 100.0          # donor vectors are per 100 g
    else:
        return out, 0

    def ratio(parent: str) -> float:
        b, d = g(base, parent), g(donor, parent) * scale
        if np.isnan(b) or np.isnan(d) or d < 0.3:
            return 1.0
        return float(np.clip(b / d, 0.0, 4.0))

    r_fat, r_prot, r_carb = ratio(F), ratio(P), ratio(C)
    filled = 0
    for n, i in IDX.items():
        if not np.isnan(out[i]) or np.isnan(donor[i]):
            continue
        val = donor[i] * scale
        if n in FAT_KIDS:
            val *= r_fat
        elif n in AMINO:
            val *= r_prot
        elif n in CARB_KIDS:
            val *= r_carb
        out[i] = val
        filled += 1
    # keep the parts within their wholes
    fat = g(out, F)
    if not np.isnan(fat):
        parts = [IDX[n] for n in ("Saturated (g)", "Monounsaturated (g)", "Polyunsaturated (g)")]
        tot = np.nansum(out[parts])
        if tot > fat * 1.02 and tot > 0:
            was_blank = [i for i in parts if np.isnan(base[i])]
            fixed = tot - np.nansum(out[was_blank])
            room = max(fat - fixed, 0.0)
            cur = np.nansum(out[was_blank])
            if cur > 0:
                out[was_blank] = out[was_blank] * room / cur
    carbs = g(out, C)
    if not np.isnan(carbs):
        fib = IDX[FIBER]
        if np.isnan(base[fib]) and not np.isnan(out[fib]) and out[fib] > carbs:
            out[fib] = carbs
        if np.isnan(base[IDX[NET]]):
            out[IDX[NET]] = max(carbs - (0.0 if np.isnan(out[fib]) else out[fib]), 0.0)
    return out, filled


def chain(vectors: List[np.ndarray]) -> np.ndarray:
    """First vector, with its blanks filled from the later ones in turn."""
    out = vectors[0].copy()
    for donor in vectors[1:]:
        out, _ = fill_from(out, donor, base_grams=100.0)
    return out


# --- reference lookups ----------------------------------------------------------

class Reference:
    def __init__(self):
        self.foods, self.portions = refdb.load()
        self.by_ref = self.foods.set_index("ref")
        self.index = refdb.Index(self.foods)
        self._first = {t[0] for t in self.index.toks if t}

    def vector(self, spec: str) -> Tuple[np.ndarray, str]:
        """Per-100 g vector for 'ref | ref' chains and '0.6*ref + 0.4*ref' mixes."""
        names = []
        parts = []
        for alt in [s.strip() for s in spec.split("|") if s.strip()]:
            mix = np.zeros(len(NUTRIENTS))
            seen = np.zeros(len(NUTRIENTS), dtype=bool)
            total = 0.0
            for term in alt.split("+"):
                term = term.strip()
                w = 1.0
                if "*" in term:
                    a, term = term.split("*", 1)
                    w, term = float(a), term.strip()
                if term not in self.by_ref.index:
                    raise KeyError(f"unknown reference '{term}'")
                v = self.by_ref.loc[term, NUTRIENTS].to_numpy(dtype=float)
                mix += np.nan_to_num(v) * w
                seen |= ~np.isnan(v)
                total += w
                names.append(str(self.by_ref.at[term, "name"]))
            v = np.where(seen, mix / total, np.nan)
            parts.append(v)
        return chain(parts), "; ".join(names)

    @staticmethod
    def _extra_rank(how: str) -> Tuple[int, str]:
        """How far to trust a reference food's choline / iodine value, best first."""
        if how.startswith("~"):
            return 2, "analogue"
        if how.startswith("typical"):
            return 3, "typical"
        if how == "ingredients":
            return 1, "ingredients"
        return 0, "measured"            # measured, or set by hand in data/reference_extras.tsv

    def extra(self, spec: str) -> Tuple[np.ndarray, List[str]]:
        """Choline and iodine per 100 g for a 'ref | ref' chain or a '0.6*ref + 0.4*ref' mix,
        and how each value was obtained.  Along a chain, a measured value beats a borrowed one."""
        best, rank, label = XNAN.copy(), [9] * len(EXTRA), [""] * len(EXTRA)
        for alt in [s.strip() for s in spec.split("|") if s.strip()]:
            vals, seen = np.zeros(len(EXTRA)), np.zeros(len(EXTRA), dtype=bool)
            lead, ranks, names, total = [-1.0] * len(EXTRA), [0] * len(EXTRA), [""] * len(EXTRA), 0.0
            for term in alt.split("+"):
                term, w = term.strip(), 1.0
                if "*" in term:
                    a, term = term.split("*", 1)
                    w, term = float(a), term.strip()
                if term not in self.by_ref.index:
                    raise KeyError(f"unknown reference '{term}'")
                row = self.by_ref.loc[term]
                for k, col in enumerate(EXTRA):
                    if pd.notna(row[col]):
                        part = float(row[col]) * w
                        vals[k] += part
                        seen[k] = True
                        if part > lead[k]:          # a mix is described by the part that supplies most of it
                            lead[k] = part
                            ranks[k], names[k] = self._extra_rank(str(row[col + " from"]))
                total += w
            for k in range(len(EXTRA)):
                if seen[k] and ranks[k] < rank[k]:
                    best[k], rank[k], label[k] = vals[k] / total, ranks[k], names[k]
        return best, label

    _UNIT_WORDS = [("tablespoon", r"tbsp|tablespoon"), ("tbsp", r"tbsp|tablespoon"), ("teaspoon", r"tsp|teaspoon"),
                   ("tsp", r"tsp|teaspoon"), ("cup", r"\bcup"), ("slice", r"slice"), ("small", r"small"),
                   ("medium", r"medium"), ("large", r"large"), ("sandwich", r"sandwich"), ("bagel", r"bagel"),
                   ("pizza", r"pizza|pie"), ("fillet", r"fillet|filet"), ("bar", r"\bbar"), ("bottle", r"bottle"),
                   ("can", r"\bcan"), ("cracker", r"cracker"), ("chip", r"chip"), ("piece", r"piece|each|item"),
                   ("each", r"each|item|piece|whole|medium"), ("serving", r"serving|portion|item|each"),
                   ("portion", r"serving|portion|item|each"), ("pack", r"pack|container|serving"),
                   ("per", r"serving|portion|item|each")]

    def portion_grams(self, spec: str, unit: str) -> Optional[float]:
        """Weight of one logged unit, from the reference food's portion table."""
        m = re.match(r"^x\s*([\d.]+)\s*(.*)$", unit.strip())
        mult, word = (float(m.group(1)), m.group(2)) if m else (1.0, unit)
        word = word.lower().strip()
        g100 = re.match(r"^(per\s*)?(100)\s*(g|ml)$", word)
        if g100:
            # "x 250.0 100 ml" is how some custom servings export: it means 250 ml
            return mult if (m and mult >= 10) else 100.0 * mult
        if word in ("ml", "g"):
            return mult
        pattern = next((pat for key, pat in self._UNIT_WORDS if word.startswith(key) or f" {key}" in f" {word}"), None)
        if pattern is None:
            return None
        refs = re.findall(r"(?:sr|fndds|ff|cofid):[\w\-]+", spec.split("|")[0]) + re.findall(r"(?:sr|fndds|ff):[\w\-]+", spec)
        size = 0.8 if word.startswith("small") else 1.25 if word.startswith("large") else 1.0
        whole = r"fruit|whole|each|item|piece|medium|serving"
        for pat, factor in ((pattern, 1.0), (whole if re.match(r"small|medium|large|each|piece|serving|portion|per", word) else None, size)):
            if pat is None:
                continue
            for ref in refs:
                ports = self.portions[self.portions["ref"] == ref]
                for desc, grams in zip(ports["desc"], ports["gram_weight"]):
                    desc = str(desc).lower()
                    if re.search(pat, desc) and grams and grams > 0 and "guideline" not in desc:
                        lead = re.match(r"^([\d.]+)", desc)
                        n = float(lead.group(1)) if lead and float(lead.group(1)) > 0 else 1.0
                        return float(grams) / n * mult * factor
        return None

    def propose(self, food: str, kcal_100g: Optional[float], category: Optional[str] = None) -> Tuple[Optional[str], float, str]:
        """Best automatic match: (ref chain, score, matched name)."""
        segs = [p.strip() for p in food.split(",")]
        query = food
        if len(segs) >= 2:
            head = refdb.tokens(segs[0])
            if head and not any(t in self._first for t in head):     # "Tesco, ..." -> drop the brand
                query = ", ".join(segs[1:])
        k = kcal_100g if kcal_100g and kcal_100g > 0 else None
        res = self.index.search(query, k=1, kcal_100g=k, category=category)
        if not len(res):
            return None, 0.0, ""
        top = res.iloc[0]
        spec = top["ref"]
        if not spec.startswith(("sr:", "fndds:")):     # add a USDA donor for caffeine / amino acids etc.
            alt = self.index.search(query, k=1, kcal_100g=top["Energy (kcal)"], sources=["sr", "fndds"], category=category)
            if len(alt) and alt.iloc[0]["score"] >= 0.3:
                spec += " | " + alt.iloc[0]["ref"]
        return spec, float(top["score"]), str(top["name"])


# --- curated inputs ---------------------------------------------------------------

def load_food_map() -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    if not os.path.exists(FOOD_MAP_CSV):
        return out
    with open(FOOD_MAP_CSV, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("food"):
                out[row["food"]] = {k: (v or "").strip() for k, v in row.items()}
    return out


def load_labels() -> Dict[str, Dict[str, np.ndarray]]:
    """labels.csv (long format): food, unit, nutrient, value[, note].

    Values are per ONE logged unit of the food (unit text exactly as in the
    export, e.g. ``x 2.0 capsules`` or ``g``).  Nutrient names may omit the
    unit suffix ("Magnesium" for "Magnesium (mg)")."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    if not os.path.exists(LABELS_CSV):
        return out
    short = {n.rsplit(" (", 1)[0].lower(): n for n in NUTRIENTS}
    short.update({n.lower(): n for n in NUTRIENTS})
    with open(LABELS_CSV, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(line for line in fh if not line.lstrip().startswith("#")):
            name = short.get((row.get("nutrient") or "").strip().lower())
            if not row.get("food") or name is None or (row.get("value") or "").strip() == "":
                continue
            v = out.setdefault(row["food"], {}).setdefault(row["unit"], NAN.copy())
            v[IDX[name]] = float(row["value"])
    return out


def load_label_extras() -> Dict[str, Dict[str, np.ndarray]]:
    """The choline / iodine rows of labels.csv, per one logged unit (same conventions as ``load_labels``)."""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    if not os.path.exists(LABELS_CSV):
        return out
    short = {n.rsplit(" (", 1)[0].lower(): k for k, n in enumerate(EXTRA)}
    short.update({n.lower(): k for k, n in enumerate(EXTRA)})
    with open(LABELS_CSV, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(line for line in fh if not line.lstrip().startswith("#")):
            k = short.get((row.get("nutrient") or "").strip().lower())
            if not row.get("food") or k is None or (row.get("value") or "").strip() == "":
                continue
            out.setdefault(row["food"], {}).setdefault(row["unit"], XNAN.copy())[k] = float(row["value"])
    return out


def load_recipes() -> Dict[str, dict]:
    if not os.path.exists(RECIPES_YAML):
        return {}
    import yaml
    with open(RECIPES_YAML, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def parse_units(text: str) -> Dict[str, float]:
    out = {}
    for part in (text or "").split(";"):
        if "=" in part:
            k, v = part.rsplit("=", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out


# Typical calories in one logged serving, by Cronometer category - only used to
# split a day's unexplained calories between entries that have no other clue.
TYPICAL_KCAL = {
    "": 500.0, "Meals, Entrees, and Sidedishes": 450.0, "Restaurant Foods": 450.0, "Fast Foods": 450.0,
    "Fruits and Fruit Juices": 70.0, "Vegetables and Vegetable Products": 30.0, "Beverages": 60.0,
    "Dairy and Egg Products": 110.0, "Sweets": 150.0, "Snacks": 150.0, "Baked Products": 160.0,
    "Breakfast Cereals": 150.0, "Cereal Grains and Pasta": 200.0, "Soups, Sauces, and Gravies": 60.0,
    "Fats and Oils": 100.0, "Nut and Seed Products": 150.0, "Finfish and Shellfish Products": 200.0,
    "Poultry Products": 250.0, "Beef Products": 250.0, "Pork Products": 250.0,
    "Lamb, Veal, and Game Products": 250.0, "Sausages and Luncheon Meats": 150.0,
    "Legumes and Legume Products": 150.0, "Spices and Herbs": 5.0, "Supplements": 0.0,
}
GENERIC_UNIT_G = {"oz": 28.35, "ml": 1.0, "fl oz": 29.57, "lb": 453.6, "kg": 1000.0, "L": 1000.0, "l": 1000.0}


# --- the build ---------------------------------------------------------------------

class Build:
    def __init__(self):
        self.rows, self.old, self.daily, self.parsed = inputs.load_all()
        self._apply_aliases()
        self.ref = Reference()
        self.food_map = load_food_map()
        self.labels = load_labels()
        self.label_extras = load_label_extras()
        self.recipes = load_recipes()
        self.notes: List[str] = []
        self.category = self.rows.groupby("Food Name")["Category"].first().to_dict()
        self._profile_cache: Dict[str, Optional[dict]] = {}
        self._build_library()

    def _apply_aliases(self):
        """data/aliases.csv: diary entries logged under a stand-in name.

        ``food, from, to, treat_as`` - rows of ``food`` dated from..to (either may
        be blank) are resolved as ``treat_as`` instead, so they stop inheriting the
        stand-in's own record.  The output keeps the logged name and says so."""
        rows = self.rows
        rows["logged_name"] = rows["Food Name"]
        self.aliased = 0
        if not os.path.exists(ALIASES_CSV):
            return
        with open(ALIASES_CSV, newline="", encoding="utf-8") as fh:
            for a in csv.DictReader(line for line in fh if not line.lstrip().startswith("#")):
                if not a.get("food") or not a.get("treat_as"):
                    continue
                hit = (rows["logged_name"] == a["food"]) & (rows["Day"] >= (a.get("from") or "0000")) & (rows["Day"] <= (a.get("to") or "9999"))
                rows.loc[hit, "Food Name"] = a["treat_as"]
                rows.loc[hit, "old_row"] = -1
                self.aliased += int(hit.sum())

    # Cronometer's own numbers, from the old detailed export -----------------------
    def _build_library(self):
        rows, old = self.rows, self.old
        m = rows[rows["old_row"] >= 0]
        vals = old.loc[m["old_row"].to_numpy(), NUTRIENTS].to_numpy(dtype=float)
        self.old_vec = {i: vals[k] for k, i in enumerate(m.index)}        # row id -> exact vector
        df = pd.DataFrame(vals, columns=NUTRIENTS, index=m.index)
        df["food"], df["unit"], df["qty"], df["grams"] = m["Food Name"], m["unit"], m["qty"], m["grams"]
        self.unit_vec: Dict[Tuple[str, str], np.ndarray] = {}
        for (food, unit), grp in df.groupby(["food", "unit"]):
            q = grp["qty"].sum()
            if q > 0:
                arr = grp[NUTRIENTS].to_numpy(dtype=float)
                tot = np.where(np.isnan(arr).all(axis=0), np.nan, np.nansum(arr, axis=0))
                self.unit_vec[(food, unit)] = tot / q
        # per-gram and per-kcal forms, for rows logged in a unit the old export never used
        g_unit = self.rows[self.rows["g_per_unit"].notna()].groupby(["Food Name", "unit"])["g_per_unit"].median().to_dict()
        # ... units the PDFs never show a weight for: food_map overrides, then
        # infer from calories (kcal per unit / kcal per gram of the same food)
        r = self.rows
        gk = r[r["grams"].notna() & (r["grams"] > 0) & r["kcal"].notna() & (r["kcal"] > 0)]
        kcal_g = (gk.groupby("Food Name")["kcal"].sum() / gk.groupby("Food Name")["grams"].sum()).to_dict()
        for (food, unit), v in self.unit_vec.items():
            if unit == "g" or (food, unit) in g_unit:
                continue
            override = parse_units(self.food_map.get(food, {}).get("g_per_unit", "")).get(unit)
            k = g(v, E)
            if override:
                g_unit[(food, unit)] = override
            elif food in kcal_g and not np.isnan(k) and k > 5:
                g_unit[(food, unit)] = k / kcal_g[food]
        self.g_unit = g_unit
        self.gram_vec: Dict[str, np.ndarray] = {}
        self.kcal_vec: Dict[str, np.ndarray] = {}
        self.cron_filled: Dict[str, int] = {}
        for (food, unit), v in self.unit_vec.items():
            self.cron_filled[food] = max(self.cron_filled.get(food, 0), int((~np.isnan(v)).sum()))
            gpu = 1.0 if unit == "g" else g_unit.get((food, unit))
            if gpu and food not in self.gram_vec:
                self.gram_vec[food] = v / gpu
            k = g(v, E)
            if not np.isnan(k) and k > 5 and food not in self.kcal_vec:
                self.kcal_vec[food] = v / k

    def cron_class(self, food: str) -> str:
        n = self.cron_filled.get(food)
        if n is None:
            return "none"
        return "complete" if n >= COMPLETE_AT else "partial"

    # what we know about each food ------------------------------------------------
    def food_stats(self) -> pd.DataFrame:
        r = self.rows
        f = r.groupby("Food Name").agg(rows=("qty", "size"), days=("Day", "nunique"), kcal=("kcal", "sum"),
                                       category=("Category", "first")).reset_index().rename(columns={"Food Name": "food"})
        gk = r[r["grams"].notna() & (r["grams"] > 0) & r["kcal"].notna()]
        dens = (gk.groupby("Food Name")["kcal"].sum() / gk.groupby("Food Name")["grams"].sum() * 100.0)
        f["kcal_100g"] = f["food"].map(dens)
        f["cronometer"] = f["food"].map(self.cron_class)
        return f

    def profile(self, food: str, kcal_100g: Optional[float] = None, _depth: int = 0) -> Optional[dict]:
        """Reference profile for a food: {'v100': per-100 g vector, 'how', 'match', 'conf'} or None."""
        if food in self._profile_cache:
            return self._profile_cache[food]
        self._profile_cache[food] = None
        entry = self.food_map.get(food, {})
        kind = entry.get("kind", "")
        prof = None
        if kind in ("supplement", "ignore"):
            prof = None
        elif kind == "recipe" or (not kind and food in self.recipes):
            prof = self._recipe_profile(entry.get("ref") or food, _depth)
        elif entry.get("ref"):
            try:
                v100, names = self.ref.vector(entry["ref"])
                prof = {"v100": v100, "how": "reference", "match": f"{entry['ref']} = {names}", "conf": entry.get("conf") or "medium",
                        "spec": entry["ref"]}
            except KeyError as exc:
                self.notes.append(f"food_map: {food}: {exc}")
        if prof is None and kind not in ("supplement", "ignore", "recipe"):
            spec, score, name = self.ref.propose(food, kcal_100g, self.category.get(food))
            if spec:
                v100, names = self.ref.vector(spec)
                dens_ok = True
                if kcal_100g and kcal_100g > 15 and g(v100, E) > 0:
                    dens_ok = 0.7 <= g(v100, E) / kcal_100g <= 1.43
                conf = "auto-good" if (score >= 1.2 and dens_ok) else ("auto" if score >= 0.7 and dens_ok else "auto-weak")
                prof = {"v100": v100, "how": "reference", "match": f"{spec} = {names}", "conf": conf, "spec": spec}
        if prof is not None:
            prof["basis"] = entry.get("basis") or "kcal"
        self._profile_cache[food] = prof
        return prof

    def food_per_gram(self, food: str, _depth: int = 0) -> Optional[np.ndarray]:
        """Best per-gram vector for a food named in a recipe: Cronometer's own
        numbers where it has them, blanks filled from its reference profile."""
        base = self.gram_vec.get(food)
        prof = self.profile(food, _depth=_depth + 1) if _depth < 4 else None
        if base is not None:
            v = base * 100.0
            if prof is not None and self.food_map.get(food, {}).get("kind") != "supplement":
                v, _ = fill_from(v, prof["v100"], base_grams=100.0)
            return v / 100.0
        if food in self.labels and "g" in self.labels[food]:
            return self.labels[food]["g"]
        if prof is not None:
            return prof["v100"] / 100.0
        return None

    def food_extra_per_gram(self, food: str, _depth: int = 0) -> np.ndarray:
        """Choline and iodine per gram of a food named in a recipe: label values, else its reference profile."""
        lab = self.label_extras.get(food, {})
        x = lab["g"].copy() if "g" in lab else XNAN.copy()
        if np.isnan(x).any() and self.food_map.get(food, {}).get("kind") not in ("supplement", "ignore") and _depth < 4:
            prof = self.profile(food, _depth=_depth + 1)
            if prof is not None:
                if prof["how"] == "recipe":
                    y = prof["recipe_total_x"] / prof["recipe_grams"]
                else:
                    y = self.ref.extra(prof["spec"])[0] / 100.0
                x = np.where(np.isnan(x), y, x)
        return x

    def extras(self, out: pd.DataFrame) -> pd.DataFrame:
        """Add choline and iodine to every row.

        Cronometer never exported these, so nothing here comes from its own
        records: a row takes label values where labels.csv has them, otherwise
        the values of the food's reference match (or its recipe's ingredients),
        for as much of that reference food as the row's calories stand for -
        the same amount the other nutrients were scaled to.  ``Choline from``
        / ``Iodine from`` say how solid each number is: label, recipe,
        measured (in the reference table itself), ingredients (summed over a
        mixed dish's ingredient list), analogue (borrowed from the closest
        food in another table) or typical (the food class's median)."""
        out = out.copy()
        stats = self.food_stats().set_index("food")
        n = len(out)
        X = np.full((n, len(EXTRA)), np.nan)
        how = np.full((n, len(EXTRA)), "", dtype=object)
        for pos, (food, unit, qty, grams, kcal) in enumerate(zip(out["Food Name"], out["unit"], out["qty"],
                                                                out["grams"].to_numpy(dtype=float), out[E].to_numpy(dtype=float))):
            lab = self.label_extras.get(food, {})
            x = lab[unit] * qty if unit in lab else (lab["g"] * grams if ("g" in lab and not np.isnan(grams)) else None)
            if x is not None:
                known = ~np.isnan(x)
                X[pos, known], how[pos, known] = x[known], "label"
            if self.food_map.get(food, {}).get("kind", "") in ("supplement", "ignore") or not np.isnan(X[pos]).any():
                continue
            dens = stats.at[food, "kcal_100g"] if food in stats.index else np.nan
            prof = self.profile(food, None if np.isnan(dens) else float(dens))
            if prof is None:
                continue
            if prof["how"] == "recipe":
                k_rec = prof.get("published_kcal") or g(prof["recipe_total"], E)
                scale = kcal / k_rec if (not np.isnan(kcal) and kcal > 0 and k_rec and k_rec > 0) else qty
                y, label = prof["recipe_total_x"] * scale, ["recipe"] * len(EXTRA)
            else:
                x100, label = self.ref.extra(prof["spec"])
                ref_k = g(prof["v100"], E)
                by_kcal = not np.isnan(kcal) and kcal >= 5 and ref_k >= 15
                if by_kcal and (prof["basis"] != "grams" or np.isnan(grams)):
                    amount = implied_grams(kcal, ref_k, None if np.isnan(grams) else grams)[0]
                elif not np.isnan(grams):
                    amount = grams
                else:
                    continue
                y = x100 * amount / 100.0
            fill = np.isnan(X[pos]) & ~np.isnan(y)
            X[pos, fill] = y[fill]
            how[pos, fill] = np.array(label, dtype=object)[fill]
        for k, col in enumerate(EXTRA):
            out[col] = X[:, k]
            out[EXTRA_FROM[k]] = how[:, k]
        return out

    def _recipe_profile(self, key: str, depth: int) -> Optional[dict]:
        rec = self.recipes.get(key)
        if not rec:
            self.notes.append(f"recipe '{key}' is not defined in recipes.yaml")
            return None
        items = []
        aliases = self.recipes.get("_ingredients", {})
        for ing in rec.get("ingredients", []):
            grams = float(ing["g"])
            if "i" in ing:                       # shorthand from the _ingredients table
                if ing["i"] not in aliases:
                    self.notes.append(f"recipe '{key}': unknown ingredient shorthand '{ing['i']}'")
                    continue
                v100, _ = self.ref.vector(aliases[ing["i"]])
                per_g = v100 / 100.0
                x_g = self.ref.extra(aliases[ing["i"]])[0] / 100.0
            elif "ref" in ing:
                v100, _ = self.ref.vector(ing["ref"])
                per_g = v100 / 100.0
                x_g = self.ref.extra(ing["ref"])[0] / 100.0
            else:
                per_g = self.food_per_gram(ing["food"], depth)
                if per_g is None:
                    self.notes.append(f"recipe '{key}': no data for ingredient '{ing['food']}'")
                    continue
                x_g = self.food_extra_per_gram(ing["food"], depth)
            items.append({"v": per_g * grams, "role": str(ing.get("role", "")).upper(), "g": grams, "x": x_g * grams})
        if not items:
            return None
        target = rec.get("target") or {}
        if target:
            items = _fit_to_target(items, target)
        total = np.nansum(np.vstack([it["v"] for it in items]), axis=0)
        blank = np.all(np.isnan(np.vstack([it["v"] for it in items])), axis=0)
        total[blank] = np.nan
        grams = sum(it["g"] for it in items)
        v100 = total / grams * 100.0
        xs = np.vstack([it["x"] for it in items])
        total_x = np.where(np.isnan(xs).all(axis=0), np.nan, np.nansum(xs, axis=0))
        return {"v100": v100, "recipe_total_x": total_x, "how": "recipe", "match": f"recipe: {len(items)} ingredients" + (" (scaled to published macros)" if target else ""),
                "conf": rec.get("conf", "medium"), "recipe_total": total, "recipe_grams": grams,
                "per": rec.get("per", "serving"), "fixed": bool(rec.get("fixed")),
                "published_kcal": float(target["kcal"]) if target.get("kcal") else None,
                # a page whose calories equal the logged ones: its macros are what Cronometer holds
                "published": target if (target and rec.get("conf", "medium") != "low") else None}

    # rows ---------------------------------------------------------------------------
    def resolve(self) -> pd.DataFrame:
        rows = self.rows
        stats = self.food_stats().set_index("food")
        n = len(rows)
        V = np.full((n, len(NUTRIENTS)), np.nan)
        Vc = np.full((n, len(NUTRIENTS)), np.nan)        # cells that came from Cronometer / labels
        source = np.empty(n, dtype=object)
        match = np.empty(n, dtype=object)
        conf = np.empty(n, dtype=object)
        n_cron = np.zeros(n, dtype=int)
        n_fill = np.zeros(n, dtype=int)
        portion_guess = np.zeros(n, dtype=bool)
        density_limited = np.zeros(n, dtype=bool)
        grams_out = rows["grams"].to_numpy(dtype=float).copy()
        kcal_known = rows["kcal"].to_numpy(dtype=float).copy()
        for pos, (i, r) in enumerate(rows.iterrows()):
            food, unit, qty = r["Food Name"], r["unit"], r["qty"]
            entry = self.food_map.get(food, {})
            kind = entry.get("kind", "")
            grams, kcal = r["grams"], r["kcal"]
            unit_g = parse_units(entry.get("g_per_unit", ""))
            if np.isnan(grams):
                gpu = unit_g.get(unit, GENERIC_UNIT_G.get(unit))
                if gpu:
                    grams = gpu * qty
                    grams_out[pos] = grams
            guessed = False
            if np.isnan(grams) and np.isnan(kcal) and kind not in ("supplement", "ignore") \
                    and food not in self.labels and (food, unit) not in self.unit_vec:
                dens = stats.at[food, "kcal_100g"] if food in stats.index else np.nan
                p0 = self.profile(food, None if np.isnan(dens) else float(dens))
                if p0 is not None and p0.get("spec"):
                    gpu = self.ref.portion_grams(p0["spec"], unit)
                    if gpu:
                        grams, guessed = gpu * qty, True
                        grams_out[pos] = grams
            base, src, how = None, "", ""
            # 1. Cronometer's own numbers
            if i in self.old_vec:
                base, src, how = self.old_vec[i].copy(), "cronometer", "old export (same entry)"
            elif (food, unit) in self.unit_vec:
                base, src, how = self.unit_vec[(food, unit)] * qty, "cronometer", "old export (same food and unit)"
            elif food in self.gram_vec and not np.isnan(grams):
                base, src, how = self.gram_vec[food] * grams, "cronometer", "old export (by weight)"
            elif food in self.kcal_vec and not np.isnan(kcal) and kcal > 0:
                base, src, how = self.kcal_vec[food] * kcal, "cronometer", "old export (by calories)"
            # 2. label values
            elif food in self.labels and unit in self.labels[food]:
                base, src, how = self.labels[food][unit] * qty, "label", "label values (labels.csv)"
            elif food in self.labels and "g" in self.labels[food] and not np.isnan(grams):
                base, src, how = self.labels[food]["g"] * grams, "label", "label values (labels.csv)"
            if base is not None and src == "cronometer" and "same entry" not in how and not np.isnan(kcal) and kcal > 5:
                # recipes and custom foods get edited: trust today's calories over last year's density
                k_old = g(base, E)
                if not np.isnan(k_old) and k_old > 5 and abs(kcal / k_old - 1.0) > 0.03:
                    base = base * (kcal / k_old)
                    how += "; rescaled to this entry's calories"
            if base is not None and src == "cronometer" and food in self.labels:
                lab = self.labels[food]
                extra = lab[unit] * qty if unit in lab else (lab["g"] * grams if ("g" in lab and not np.isnan(grams)) else None)
                if extra is not None and (np.isnan(base) & ~np.isnan(extra)).any():
                    base = np.where(np.isnan(base), extra, base)
                    how += "; label values for cells Cronometer leaves blank"
            if base is not None:
                if np.isnan(g(base, E)) and not np.isnan(kcal) and src == "label":
                    base[IDX[E]] = kcal
                n_cron[pos] = int((~np.isnan(base)).sum())
                Vc[pos] = base
            # 3. reference profile: the whole row, or just the blanks
            prof = None
            if kind not in ("supplement", "ignore") and (base is None or np.isnan(base).any()):
                dens = stats.at[food, "kcal_100g"] if food in stats.index else np.nan
                prof = self.profile(food, None if np.isnan(dens) else float(dens))
            if base is None and prof is not None:
                v100 = prof["v100"]
                ref_k = g(v100, E)
                if prof["how"] == "recipe" and prof.get("published_kcal"):
                    # a meal with published per-portion figures: the entry's calories say how many portions it was
                    portions = kcal / prof["published_kcal"] if (not np.isnan(kcal) and kcal > 0) else qty
                    base = prof["recipe_total"] * portions
                    base[IDX[E]] = prof["published_kcal"] * portions
                    grams_out[pos] = prof["recipe_grams"] * portions
                    pub = prof.get("published")
                    if pub and not np.isnan(kcal):
                        for col_name, key, kids in ((P, "protein", AMINO), (NET, "carbs", ["Sugars (g)", "Starch (g)", "Added Sugars (g)"]),
                                                    (F, "fat", FAT_KIDS)):
                            was, now = base[IDX[col_name]], float(pub[key]) * portions
                            if was > 0.05:
                                for kid in kids:
                                    base[IDX[kid]] *= now / was
                            base[IDX[col_name]] = now
                        fib = base[IDX[FIBER]]
                        base[IDX[C]] = base[IDX[NET]] + (0.0 if np.isnan(fib) else fib)
                        for col_name in (E, P, NET, F):
                            Vc[pos, IDX[col_name]] = base[IDX[col_name]]
                elif prof["how"] == "recipe" and prof.get("per") and unit.lower().strip() in (str(prof["per"]).lower(), "full recipe", "serving", "portion") \
                        and (np.isnan(kcal) or kcal <= 0 or prof.get("fixed")):
                    base = prof["recipe_total"] * qty
                elif prof["basis"] != "grams" and not np.isnan(kcal) and kcal > 0 and ref_k >= 15:
                    if prof["how"] == "recipe":
                        eff, limited = kcal / ref_k * 100.0, False
                    else:
                        eff, limited = implied_grams(kcal, ref_k, None if np.isnan(grams) else grams)
                    base = v100 * (eff / 100.0)
                    base[IDX[E]] = kcal
                    density_limited[pos] = limited
                elif not np.isnan(grams):
                    base = v100 * grams / 100.0
                elif prof["how"] == "recipe":
                    base = prof["recipe_total"] * qty
                if base is not None:
                    src, how = prof["how"], prof["match"]
                    n_fill[pos] = int((~np.isnan(base)).sum())
                    k_now = g(base, E)
                    if prof["how"] == "recipe" and not np.isnan(kcal) and kcal > 5 and k_now > 5 and abs(kcal / k_now - 1) < 0.25:
                        base = base * (kcal / k_now)          # small drift between our ingredient data and Cronometer's
                    if np.isnan(grams_out[pos]) and ref_k > 0 and not np.isnan(g(base, E)) and prof["how"] != "recipe":
                        grams_out[pos] = g(base, E) / ref_k * 100.0          # implied weight
            elif base is not None and prof is not None:
                filled, k = fill_from(base, prof["v100"], base_grams=None if np.isnan(grams) else grams)
                if k:
                    base, n_fill[pos] = filled, k
                    src = src + "+reference" if prof["how"] == "reference" else src + "+" + prof["how"]
                    how = how + "; blanks from " + prof["match"]
            if base is None:
                base = NAN.copy()
                if not np.isnan(kcal):
                    base[IDX[E]] = kcal
                    src, how = "kcal_only", "no nutrient source mapped"
                else:
                    src, how = "unresolved", "no nutrient source and no calories"
            if guessed and base is not None and src not in ("kcal_only", "unresolved"):
                how += "; portion weight from the reference table"
                portion_guess[pos] = True
            elif np.isnan(kcal) and src in ("recipe", "reference") and kind != "supplement":
                portion_guess[pos] = True        # calories estimated, not Cronometer's: adjustable in fit_days
            V[pos] = base
            source[pos], match[pos] = src, how
            conf[pos] = (prof or {}).get("conf", "") if "reference" in src or "recipe" in src else ""
            if density_limited[pos]:
                conf[pos] = "low"
                match[pos] = how + "; calorie density far from the match, amount limited"
        out = rows[["row", "Day", "Time", "Group", "Food Name", "logged_name", "Amount", "Category", "qty", "unit", "kcal_src"]].copy()
        for k, name in enumerate(NUTRIENTS):
            out[name] = V[:, k]
        out["grams"] = grams_out
        out["kcal_known"] = kcal_known
        out["source"], out["match"], out["match_conf"] = source, match, conf
        out["cells_cronometer"], out["cells_filled"] = n_cron, n_fill
        out["portion_guess"] = portion_guess
        self.V_known = Vc
        return out

    # days without printed-diary calories ---------------------------------------------
    def fit_days(self, out: pd.DataFrame) -> pd.DataFrame:
        """Make each day's calories add up to Cronometer's daily total.

        On days the PDFs don't cover, some rows only have a guessed portion
        (or nothing).  The day's total is still known, so guessed rows are
        scaled together, and rows with nothing share what is left over."""
        out = out.copy()
        daily = self.daily.set_index("Day")["Energy (kcal)"].astype(float)
        cols = NUTRIENTS
        notes = []
        for day, idx in out.groupby("Day").groups.items():
            if day not in daily.index:
                continue
            sub = out.loc[idx]
            energy = sub[E]
            guess = sub["portion_guess"] & energy.notna()
            none = energy.isna() & ~sub["Food Name"].map(lambda f: self.food_map.get(f, {}).get("kind") == "supplement")
            if not guess.any() and not none.any():
                continue
            solid = energy[~guess & ~none].sum()
            left = float(daily[day]) - float(solid)
            g_sum = float(energy[guess].sum())
            if none.any():
                spare = left - g_sum
                # split what's left in proportion to a typical serving of each kind of food
                prior = {i: TYPICAL_KCAL.get(out.at[i, "Category"], 150.0) * float(np.clip(out.at[i, "qty"], 0.25, 4.0))
                         for i in sub.index[none]}
                total_prior = sum(prior.values())
                for i in sub.index[none]:
                    food = out.at[i, "Food Name"]
                    prof = self.profile(food)
                    share = spare * prior[i] / total_prior if (spare > 0 and total_prior > 0) else np.nan
                    if np.isnan(share) or share < 1:
                        continue
                    if prof is not None and g(prof["v100"], E) >= 15:
                        v = prof["v100"] * (implied_grams(share, g(prof["v100"], E), None)[0] / 100.0)
                        v[IDX[E]] = share
                        had = out.loc[i, cols].to_numpy(dtype=float)          # e.g. a label's caffeine figure
                        v = np.where(np.isnan(had), v, had)
                        out.loc[i, cols] = v
                        out.at[i, "source"], out.at[i, "match"] = prof["how"], prof["match"] + "; calories = share of the day's unexplained total"
                        out.at[i, "match_conf"] = "low"
                    else:
                        out.at[i, E] = share
                        out.at[i, "source"], out.at[i, "match"] = "kcal_only", "calories = share of the day's unexplained total"
                    out.at[i, "portion_guess"] = True
            elif g_sum > 0 and left > 0:
                f = float(np.clip(left / g_sum, 0.5, 2.0))
                rows_i = sub.index[guess]
                out.loc[rows_i, cols] = out.loc[rows_i, cols].to_numpy(dtype=float) * f
                out.loc[rows_i, "grams"] = out.loc[rows_i, "grams"] * f
        return out

    # what Cronometer itself would add up for these rows ------------------------------
    def is_branded(self, food: str) -> bool:
        head = food.split(",")[0].strip()
        if "," not in food:
            return False
        if head.lower() in BRANDS_IN_REFERENCE:
            return True
        toks = refdb.tokens(head)
        return bool(toks) and not any(t in self.ref._first for t in toks)

    def cron_view(self, out: pd.DataFrame) -> np.ndarray:
        """Row values as Cronometer's own totals would count them: its real
        cells where we have them; for rows we estimated, everything for
        generic database foods, the label panel for branded foods and only
        energy/macros for the user's custom foods (blank = 0)."""
        V = out[NUTRIENTS].to_numpy(dtype=float)
        view = np.zeros_like(V)
        label_cols = [IDX[n] for n in LABEL_PANEL]
        macro_cols = [IDX[n] for n in (E, P, C, F, NET)]
        for pos, (food, cat, src) in enumerate(zip(out["Food Name"], out["Category"], out["source"])):
            if src.startswith(("cronometer", "label")):
                view[pos] = np.nan_to_num(self.V_known[pos])
            elif src.startswith("recipe"):
                rec = self.recipes.get(self.food_map.get(food, {}).get("ref") or food, {})
                scope = rec.get("cronometer_has", "all")
                cols = macro_cols if scope == "macros" else label_cols if scope == "label" else range(V.shape[1])
                view[pos, list(cols)] = np.nan_to_num(V[pos, list(cols)])
            elif src == "reference":
                scope = self.food_map.get(food, {}).get("cronometer_has", "")
                if not scope:
                    scope = "macros" if not cat else ("label" if self.is_branded(food) else "all")
                cols = macro_cols if scope == "macros" else label_cols if scope == "label" else range(V.shape[1])
                view[pos, list(cols)] = np.nan_to_num(V[pos, list(cols)])
            else:
                view[pos, IDX[E]] = np.nan_to_num(V[pos, IDX[E]])
        return view

    # protein / net carbs / fat of estimated foods, fitted to Cronometer's totals -------
    def calibrate_macros(self, out: pd.DataFrame) -> pd.DataFrame:
        """Nudge the macros of reference-matched foods so meals and days add up.

        Cronometer still reports protein, net carbs and fat per meal (printed
        diary, whole grams) and per day (daily summary).  Foods whose macros
        came from a look-alike reference food get one multiplier per macro,
        fitted by ridge least squares: as close to 1 as the totals allow.
        Rows carrying Cronometer's or a label's own macros are never changed.
        """
        out = out.copy()
        macros = [P, NET, F]
        mi = [IDX[m] for m in macros]
        V = out[NUTRIENTS].to_numpy(dtype=float)
        V, solved = self._solve_clean_meals(out, V)
        known = ~np.isnan(self.V_known[:, mi])                    # (rows, 3) fixed cells
        known |= np.isin(out["Food Name"].to_numpy(), list(solved))[:, None]
        est = np.nan_to_num(V[:, mi])
        adjustable = ~known & (est > 0)
        foods = sorted(set(out["Food Name"][adjustable.any(axis=1)]))
        col = {f: j for j, f in enumerate(foods)}
        nf = len(foods)
        if not nf:
            self.macro_scale = pd.DataFrame()
            return out
        fcol = np.array([col.get(f, -1) for f in out["Food Name"]])
        rows_A, rows_y = [], []

        def add_group(mask: np.ndarray, targets: Dict[int, float], sigma: float):
            for k, target in targets.items():
                if target is None or np.isnan(target):
                    continue
                a = np.zeros(3 * nf)
                fixed = 0.0
                for pos in np.where(mask)[0]:
                    if adjustable[pos, k]:
                        a[3 * fcol[pos] + k] += est[pos, k]
                    else:
                        fixed += est[pos, k]
                if a.any():
                    rows_A.append(a / sigma)
                    rows_y.append((target - fixed) / sigma)

        day_arr, grp_arr = out["Day"].to_numpy(), out["Group"].to_numpy()
        energy_ok = out[E].notna().to_numpy() | (out["Category"] == "Supplements").to_numpy()
        for meal in self.parsed.meals:
            if meal["group"] == "Uncategorized":
                continue
            mask = (day_arr == meal["day"]) & (grp_arr == meal["group"])
            if mask.any() and energy_ok[mask].all():
                add_group(mask, {0: meal["protein"], 1: meal["carbs"], 2: meal["fat"]}, sigma=0.7)
        daily = self.daily.set_index("Day")
        for day in sorted(set(day_arr)):
            if day not in daily.index:
                continue
            mask = day_arr == day
            if not energy_ok[mask].all():
                continue
            row = daily.loc[day]
            add_group(mask, {0: float(row[P]), 1: float(row[NET]), 2: float(row[F])}, sigma=0.4)
        # each food's macros should still roughly explain its calories
        kcal = np.nan_to_num(out[E].to_numpy(dtype=float))
        fiber = np.nan_to_num(out[FIBER].to_numpy(dtype=float))
        alc = np.nan_to_num(out[ALC].to_numpy(dtype=float))
        for f, j in col.items():
            m = (fcol == j) & adjustable.all(axis=1)
            tot = kcal[m].sum()
            if tot < 50:
                continue
            a = np.zeros(3 * nf)
            a[3 * j + 0] = 4.0 * est[m, 0].sum()
            a[3 * j + 1] = 4.0 * est[m, 1].sum()
            a[3 * j + 2] = 9.0 * est[m, 2].sum()
            sigma = 0.08 * tot
            rows_A.append(a / sigma)
            rows_y.append((tot - 2.0 * fiber[m].sum() - 7.0 * alc[m].sum()) / sigma)
        tau = 0.30                                    # how far a multiplier may drift without evidence
        A = np.vstack(rows_A + [np.eye(3 * nf) / tau])
        y = np.concatenate([np.array(rows_y), np.ones(3 * nf) / tau])
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        sol = np.clip(sol, 0.4, 2.5)
        scale = sol.reshape(nf, 3)
        # apply
        for pos in range(len(out)):
            j = fcol[pos]
            if j < 0:
                continue
            sp, sn, sf = (scale[j, k] if adjustable[pos, k] else 1.0 for k in range(3))
            if sp != 1.0:
                V[pos, IDX[P]] *= sp
                for a_ in AMINO:
                    V[pos, IDX[a_]] *= sp
            if sn != 1.0:
                for c_ in (NET, "Sugars (g)", "Starch (g)", "Added Sugars (g)"):
                    V[pos, IDX[c_]] *= sn
            if sf != 1.0:
                V[pos, IDX[F]] *= sf
                for k_ in FAT_KIDS:
                    V[pos, IDX[k_]] *= sf
            if sn != 1.0 or np.isnan(V[pos, IDX[C]]):
                net, fib = V[pos, IDX[NET]], V[pos, IDX[FIBER]]
                if not np.isnan(net):
                    V[pos, IDX[C]] = net + (0.0 if np.isnan(fib) else fib)
        out[NUTRIENTS] = V
        self.macro_scale = pd.DataFrame(scale, index=foods, columns=["protein_x", "net_carbs_x", "fat_x"])
        return out

    def _solve_clean_meals(self, out: pd.DataFrame, V: np.ndarray) -> Tuple[np.ndarray, Dict[str, dict]]:
        """Exact macros for foods that are the only unknown in a printed meal.

        meal total - (foods whose macros Cronometer gave us) = the remaining
        food's protein / net carbs / fat, to the gram.  A food solved this way
        makes other meals solvable in turn, so repeat until nothing changes."""
        mi = [IDX[m] for m in (P, NET, F)]
        V = V.copy()
        src = out["source"].to_numpy()
        food = out["Food Name"].to_numpy()
        kcal = np.nan_to_num(V[:, IDX[E]])
        day, grp = out["Day"].to_numpy(), out["Group"].to_numpy()
        supp = np.array([self.food_map.get(f, {}).get("kind") == "supplement" for f in food])
        has_cells = ~np.isnan(self.V_known[:, mi]).any(axis=1)
        is_known = np.array([s_.startswith("cronometer") for s_ in src]) | has_cells | supp
        meals = [(m, (day == m["day"]) & (grp == m["group"])) for m in self.parsed.meals if m["group"] != "Uncategorized"]
        meals = [(m, mask) for m, mask in meals if mask.any()]
        solved: Dict[str, dict] = {}
        for _ in range(6):
            found: Dict[str, List[np.ndarray]] = {}
            weight: Dict[str, List[float]] = {}
            for m, mask in meals:
                unknown = sorted(set(food[mask & ~is_known]))
                if len(unknown) != 1:
                    continue
                f = unknown[0]
                tgt = mask & (food == f)
                k = kcal[tgt].sum()
                if k < 25:
                    continue
                fixed = np.nansum(np.nan_to_num(V[mask & ~tgt][:, mi]), axis=0)
                found.setdefault(f, []).append((np.array([m["protein"], m["carbs"], m["fat"]]) - fixed) / k)
                weight.setdefault(f, []).append(k)
            new = 0
            for f, vals in found.items():
                arr, w = np.array(vals), np.array(weight[f])
                med = np.median(arr, axis=0)
                spread = np.abs(arr - med).max(axis=0) * w.max()          # grams, at the largest meal
                if (len(arr) >= 2 and (spread <= 2.0).all()) or (len(arr) == 1 and w[0] >= 150):
                    per_kcal = np.clip(med, 0.0, None)
                    rows_f = np.where(food == f)[0]
                    for pos in rows_f:
                        if kcal[pos] <= 0:
                            continue
                        old_p, old_n, old_f = (np.nan_to_num(V[pos, i]) for i in mi)
                        newv = per_kcal * kcal[pos]
                        for tgt_col, kids, o, nval in ((IDX[P], AMINO, old_p, newv[0]),
                                                       (IDX[NET], ["Sugars (g)", "Starch (g)", "Added Sugars (g)"], old_n, newv[1]),
                                                       (IDX[F], FAT_KIDS, old_f, newv[2])):
                            ratio = nval / o if o > 0.05 else np.nan
                            V[pos, tgt_col] = nval
                            for kid in kids:
                                if not np.isnan(ratio) and not np.isnan(V[pos, IDX[kid]]):
                                    V[pos, IDX[kid]] *= float(np.clip(ratio, 0.0, 5.0))
                        fib = V[pos, IDX[FIBER]]
                        V[pos, IDX[C]] = V[pos, IDX[NET]] + (0.0 if np.isnan(fib) else fib)
                    is_known |= food == f
                    solved[f] = {"meals": len(arr), "protein_per_100kcal": per_kcal[0] * 100, "net_carbs_per_100kcal": per_kcal[1] * 100,
                                 "fat_per_100kcal": per_kcal[2] * 100}
                    new += 1
            if not new:
                break
        self.solved_meals = solved
        return V, solved

    # outputs ------------------------------------------------------------------------------
    def grade(self, out: pd.DataFrame) -> pd.Series:
        """A-E: how much to trust a row (see README)."""
        grades = []
        for src, conf, ncron, guess, ksrc in zip(out["source"], out["match_conf"], out["cells_cronometer"],
                                                 out["portion_guess"], out["kcal_src"]):
            if src in ("unresolved", "kcal_only"):
                grades.append("E")
            elif src == "cronometer" and ncron >= COMPLETE_AT:
                grades.append("A")
            elif src.startswith(("cronometer", "label")) or (src == "recipe" and conf == "high"):
                grades.append("B" if not guess else "D")
            elif guess or str(conf).startswith("auto-weak") or conf == "low":
                grades.append("D")
            elif str(conf).startswith("auto"):
                grades.append("C" if conf == "auto-good" else "D")
            else:
                grades.append("C")
        return pd.Series(grades, index=out.index)

    def write(self, out: pd.DataFrame) -> Dict[str, str]:
        os.makedirs(OUT, exist_ok=True)
        out = out.copy()
        out["grade"] = self.grade(out)
        paths = {}
        # 1. servings, in the old detailed-export layout plus provenance columns
        cols = ["Day", "Time", "Group", "Food Name", "Amount"] + NUTRIENTS + ["Category"]
        extra = ["grams", "grade", "source", "match", "kcal_source", "cells_from_cronometer", "cells_filled"]
        if EXTRA[0] in out.columns:                   # choline and iodine go last, after the old layout
            extra += EXTRA + EXTRA_FROM
            out[EXTRA] = out[EXTRA].clip(lower=0)
        sv = out.rename(columns={"kcal_src": "kcal_source", "cells_cronometer": "cells_from_cronometer"})
        stand_in = sv["logged_name"] != sv["Food Name"]          # rows resolved under another name (aliases.csv)
        sv.loc[stand_in, "match"] = "treated as '" + sv.loc[stand_in, "Food Name"] + "' (aliases.csv); " + sv.loc[stand_in, "match"].astype(str)
        sv["Food Name"] = sv["logged_name"]
        if EXTRA[0] in sv.columns:
            sv[EXTRA] = sv[EXTRA].round(2)
        sv.loc[sv["kcal_source"] == "", "kcal_source"] = "estimated"
        sv[NUTRIENTS] = sv[NUTRIENTS].clip(lower=0).round(3)
        sv["grams"] = sv["grams"].round(1)
        paths["servings"] = os.path.join(OUT, "servings_augmented.csv")
        sv[cols + extra].to_csv(paths["servings"], index=False)
        # 2. daily totals of the augmented rows + how solid each day is
        out[NUTRIENTS] = out[NUTRIENTS].clip(lower=0)
        day = out.groupby("Day")[NUTRIENTS].sum(min_count=1)
        kc = out.assign(k=out[E].fillna(0)).pivot_table(index="Day", columns="grade", values="k", aggfunc="sum").fillna(0)
        share = kc.div(kc.sum(axis=1).replace(0, np.nan), axis=0)
        for gname in "ABCDE":
            day[f"kcal_share_grade_{gname}"] = share[gname].round(3) if gname in share.columns else 0.0
        day["rows"] = out.groupby("Day").size()
        day["rows_calories_from_cronometer"] = out.assign(x=out["kcal_src"].isin(["export", "pdf"])).groupby("Day")["x"].sum()
        day[NUTRIENTS] = day[NUTRIENTS].round(2)
        if EXTRA[0] in out.columns:
            day[EXTRA] = out.groupby("Day")[EXTRA].sum(min_count=1).round(1)
        paths["daily"] = os.path.join(OUT, "daily_augmented.csv")
        day.reset_index().rename(columns={"Day": "Date"}).to_csv(paths["daily"], index=False)
        # 3. side by side with Cronometer's own daily totals
        cron = self.daily.set_index("Day")
        recs = []
        for nut in NUTRIENTS:
            if nut not in cron.columns:
                continue
            c = pd.to_numeric(cron[nut], errors="coerce").reindex(day.index)
            a = day[nut]
            for d in day.index:
                recs.append((d, nut, c[d], a[d]))
        comp = pd.DataFrame(recs, columns=["Date", "nutrient", "cronometer_total", "augmented_total"])
        comp["difference"] = (comp["augmented_total"] - comp["cronometer_total"]).round(2)
        paths["comparison"] = os.path.join(OUT, "daily_comparison.csv")
        comp.to_csv(paths["comparison"], index=False)
        # 4. per food: the to-do list
        f = out.groupby("Food Name").agg(rows=("Day", "size"), days=("Day", "nunique"), first=("Day", "min"), last=("Day", "max"),
                                         kcal=(E, "sum"), grade=("grade", lambda x: x.value_counts().index[0]),
                                         source=("source", lambda x: x.value_counts().index[0]),
                                         match=("match", "first")).reset_index()
        f["kcal"] = f["kcal"].round(0)
        f["cronometer_record"] = f["Food Name"].map(self.cron_class)
        if len(getattr(self, "macro_scale", [])):
            f = f.merge(self.macro_scale.round(2), left_on="Food Name", right_index=True, how="left")
        paths["foods"] = os.path.join(OUT, "food_resolution.csv")
        f.sort_values("kcal", ascending=False).to_csv(paths["foods"], index=False)
        self.final = out
        return paths



def _fit_to_target(items: List[dict], target: dict) -> List[dict]:
    """Scale the protein / carb / fat ingredient groups of a recipe so its
    macros hit a published per-portion target (roles P, C, F; others fixed).

    Each group gets one multiplier between 0.3 and 3, chosen by a coarse then
    a fine grid search - a meal kit can't be far from typical amounts, and a
    target that the named ingredients cannot reach should end in the nearest
    sensible compromise, not an extreme."""
    keys = [(P, "protein"), (NET, "carbs"), (F, "fat")]      # EU labelling: "carbohydrate" excludes fibre
    roles = ["P", "C", "F"]
    A = np.zeros((3, 3))
    fixed = np.zeros(3)
    for it in items:
        m = np.nan_to_num(np.array([g(it["v"], k) for k, _ in keys]))
        if it["role"] in roles:
            A[:, roles.index(it["role"])] += m
        else:
            fixed += m
    want = np.array([float(target.get(t, np.nan)) for _, t in keys])
    scale = np.ones(3)
    if not np.isnan(want).any():
        active = [j for j in range(3) if A[:, j].sum() > 0]
        lo, hi = np.log(0.3), np.log(3.0)
        centre, span = np.zeros(3), (hi - lo) / 2
        for _ in range(4):
            axes = [np.exp(np.clip(np.linspace(centre[j] - span, centre[j] + span, 21), lo, hi)) if j in active else np.array([1.0])
                    for j in range(3)]
            grid = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1)          # (3, n)
            got = A @ grid + fixed[:, None]
            # squared error in grams, plus a light pull towards typical amounts
            err = ((got - want[:, None]) ** 2).sum(axis=0) + 0.5 * (np.log(grid) ** 2).sum(axis=0)
            best = grid[:, int(np.argmin(err))]
            centre, span = np.log(best), span / 5
        scale = best
    out = []
    for it in items:
        k = scale[roles.index(it["role"])] if it["role"] in roles else 1.0
        out.append({"v": it["v"] * k, "role": it["role"], "g": it["g"] * k, "x": it.get("x", XNAN) * k})
    return out


def main() -> int:
    b = Build()
    out = b.resolve()
    out = b.fit_days(out)
    out = b.calibrate_macros(out)
    out = b.extras(out)
    paths = b.write(out)
    import report
    paths["report"] = report.write(b, b.final)
    print(b.final["grade"].value_counts().sort_index().to_string())
    for name, path in paths.items():
        print(f"{name:11} {os.path.relpath(path)}")
    for note in b.notes[:20]:
        print("note:", note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
