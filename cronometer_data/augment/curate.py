#!/usr/bin/env python3
"""Turn plain-language food matches into reference ids in data/food_map.csv.

Picking the reference food for a diary item is a judgement call, written
down as search phrases in ``data/curation.tsv``:

    <food name as in the export> <TAB> <spec> [<TAB> conf] [<TAB> cronometer_has] [<TAB> note] [<TAB> g_per_unit]

(``g_per_unit`` gives weights for logged units the diary PDFs don't cover, e.g. ``each=4; slice=40``.)

``spec`` is one or more alternatives separated by `` | `` - the first is the
main match, later ones only fill nutrients the first lacks (CoFID has no
caffeine or amino acids, FNDDS no manganese, ...).  Each alternative is

    a search phrase, optionally limited to sources:   wheat biscuits weetabix type fortified @cofid
    an explicit id:                                     sr:169040
    a weighted mix of either:                           0.6*samosa @fndds + 0.4*chickpea curry @fndds

    .venv/bin/python -I cronometer_data/augment/curate.py            # resolve + show + write food_map.csv
    .venv/bin/python -I cronometer_data/augment/curate.py --dry-run  # just show what each phrase resolves to
    .venv/bin/python -I cronometer_data/augment/curate.py --find "potato waffles" "kefir @sr,fndds"

Rows already in food_map.csv that are not in curation.tsv are left alone.
"""
from __future__ import annotations

import csv
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refdb

HERE = os.path.dirname(os.path.abspath(__file__))
CURATION_TSV = os.path.join(HERE, "data", "curation.tsv")
FOOD_MAP_CSV = os.path.join(HERE, "data", "food_map.csv")
FIELDS = ["food", "kind", "ref", "basis", "g_per_unit", "cronometer_has", "conf", "note"]
_REF = re.compile(r"^(sr|fndds|ff|cofid):[\w\-]+$")


class Resolver:
    def __init__(self):
        self.foods, _ = refdb.load()
        self.by_ref = self.foods.set_index("ref")
        self.index = refdb.Index(self.foods)

    def one(self, term: str, kcal_100g: Optional[float] = None) -> Tuple[str, str, float, float]:
        """(ref, name, kcal/100g, score) for an id or a search phrase."""
        term = term.strip()
        if _REF.match(term):
            if term not in self.by_ref.index:
                raise KeyError(term)
            return term, str(self.by_ref.at[term, "name"]), float(self.by_ref.at[term, "Energy (kcal)"]), 9.99
        sources = None
        if "@" in term:
            term, src = term.rsplit("@", 1)
            sources = [s.strip() for s in src.split(",") if s.strip()]
        res = self.index.search(term, k=1, kcal_100g=kcal_100g, sources=sources)
        if not len(res):
            raise KeyError(f"no match for '{term}'")
        r = res.iloc[0]
        return r["ref"], str(r["name"]), float(r["Energy (kcal)"]), float(r["score"])

    def spec(self, spec: str, kcal_100g: Optional[float] = None) -> Tuple[str, str]:
        """Resolve a full spec to ('ref | 0.5*ref + 0.5*ref', readable description)."""
        alts, names = [], []
        for a, alt in enumerate(s for s in spec.split("|") if s.strip()):
            terms, tnames = [], []
            parts = [t.strip() for t in alt.split(" + ")]
            for t in parts:
                w = ""
                m = re.match(r"^([\d.]+)\s*\*\s*(.+)$", t)
                if m:
                    w, t = m.group(1) + "*", m.group(2)
                ref, name, kcal, score = self.one(t, kcal_100g if (a == 0 and len(parts) == 1) else None)
                terms.append(w + ref)
                tnames.append(f"{w}{name} [{kcal:.0f}]")
            alts.append(" + ".join(terms))
            names.append(" + ".join(tnames))
        return " | ".join(alts), " | ".join(names)


def read_curation() -> List[dict]:
    rows = []
    if not os.path.exists(CURATION_TSV):
        return rows
    with open(CURATION_TSV, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            parts += [""] * (6 - len(parts))
            rows.append({"food": parts[0].strip(), "spec": parts[1].strip(), "conf": parts[2].strip() or "medium",
                         "cronometer_has": parts[3].strip(), "note": parts[4].strip(), "g_per_unit": parts[5].strip()})
    return rows


def main(argv: List[str]) -> int:
    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    res = Resolver()
    if "--find" in argv:
        for q in argv[argv.index("--find") + 1:]:
            sources = None
            if "@" in q:
                q, src = q.rsplit("@", 1)
                sources = [s.strip() for s in src.split(",")]
            print(f"\n== {q}" + (f"  @{','.join(sources)}" if sources else ""))
            print(res.index.search(q, k=8, sources=sources).to_string(index=False))
        return 0
    dry = "--dry-run" in argv
    # kcal density of each food where the diary gives weights, to steer the search
    dens: Dict[str, float] = {}
    try:
        import inputs
        rows, *_ = inputs.load_all()
        gk = rows[rows["grams"].notna() & (rows["grams"] > 0) & rows["kcal"].notna()]
        dens = (gk.groupby("Food Name")["kcal"].sum() / gk.groupby("Food Name")["grams"].sum() * 100.0).to_dict()
    except Exception as exc:                      # pragma: no cover - search still works without it
        print("note: no diary densities available:", exc)
    existing: Dict[str, dict] = {}
    if os.path.exists(FOOD_MAP_CSV):
        with open(FOOD_MAP_CSV, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                existing[row["food"]] = {k: row.get(k, "") or "" for k in FIELDS}
    problems = 0
    for item in read_curation():
        food = item["food"]
        k = dens.get(food)
        try:
            ref, desc = res.spec(item["spec"], k if k and k > 0 else None)
        except KeyError as exc:
            print(f"!! {food}: {exc}")
            problems += 1
            continue
        first_kcal = float(re.search(r"\[(\d+)\]", desc).group(1))
        flag = ""
        if k and k > 20 and " + " not in desc.split(" | ")[0] and not (0.75 <= first_kcal / k <= 1.33):
            flag = f"   <-- diary says {k:.0f} kcal/100g"
        print(f"{food[:54]:54} -> {desc[:130]}{flag}")
        old = existing.get(food, {})
        existing[food] = {"food": food, "kind": "ref", "ref": ref, "basis": old.get("basis", ""),
                          "g_per_unit": item["g_per_unit"] or old.get("g_per_unit", ""),
                          "cronometer_has": item["cronometer_has"] or old.get("cronometer_has", ""),
                          "conf": item["conf"], "note": (item["note"] or desc)[:300]}
    if dry:
        print(f"\n(dry run - food_map.csv not written; {problems} unresolved)")
        return 1 if problems else 0
    with open(FOOD_MAP_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for food in sorted(existing, key=str.lower):
            w.writerow(existing[food])
    print(f"\nwrote {len(existing)} rows to {os.path.relpath(FOOD_MAP_CSV)}; {problems} unresolved")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
