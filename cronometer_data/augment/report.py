"""Write output/report.md: what was filled in, from where, and how far to trust it."""
from __future__ import annotations

import csv
import os
from typing import List

import numpy as np
import pandas as pd

from refdb import NUTRIENTS

E, P, C, F, NET, FIBER = "Energy (kcal)", "Protein (g)", "Carbs (g)", "Fat (g)", "Net Carbs (g)", "Fiber (g)"
KEY = ["Caffeine (mg)", FIBER, "Sugars (g)", "Saturated (g)", "Sodium (mg)", "Potassium (mg)", "Calcium (mg)",
       "Magnesium (mg)", "Iron (mg)", "Zinc (mg)", "Vitamin A (µg)", "Vitamin C (mg)", "Vitamin D (IU)",
       "Vitamin E (mg)", "Vitamin K (µg)", "Folate (µg)", "B12 (Cobalamin) (µg)", "Omega-3 (g)", "Cholesterol (mg)"]
GRADES = {
    "A": "Cronometer's own complete record (old detailed export)",
    "B": "Cronometer's or a label's own numbers, blanks filled from a matched reference food; or your own recipe",
    "C": "hand-matched (or near-exact automatic) reference food, scaled to Cronometer's calories for the entry",
    "D": "weaker automatic match, or calories themselves estimated (day not in the printed diary)",
    "E": "calories only / nothing",
}


def _table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def holdout(b) -> pd.DataFrame:
    """Hide foods we have Cronometer's full record for, re-estimate them the
    way unknown foods are estimated (automatic reference match scaled to the
    entry's calories), and compare day totals with the truth."""
    import build as B

    rows, old = b.rows, b.old
    m = rows[rows["old_row"] >= 0]
    truth = old.loc[m["old_row"].to_numpy(), NUTRIENTS].to_numpy(dtype=float)
    stats = b.food_stats().set_index("food")
    est = np.full_like(truth, np.nan)
    use = np.zeros(len(m), dtype=bool)
    cache = {}
    for k, (i, r) in enumerate(m.iterrows()):
        food = r["Food Name"]
        if b.cron_class(food) != "complete" or r["Category"] == "Supplements" or "full recipe" in r["unit"]:
            continue
        if food not in cache:
            dens = stats.at[food, "kcal_100g"] if food in stats.index else np.nan
            spec, score, _ = b.ref.propose(food, None if np.isnan(dens) else float(dens), r["Category"])
            cache[food] = b.ref.vector(spec)[0] if spec else None
        v100 = cache[food]
        if v100 is None:
            continue
        kcal, grams, ref_k = truth[k, B.IDX[E]], r["grams"], v100[B.IDX[E]]
        if not np.isnan(kcal) and kcal > 0 and ref_k >= 15:
            est[k] = v100 * kcal / ref_k
        elif not np.isnan(grams):
            est[k] = v100 * grams / 100.0
        else:
            continue
        use[k] = True
    days = m["Day"].to_numpy()[use]
    t = pd.DataFrame(np.nan_to_num(truth[use]), columns=NUTRIENTS).groupby(days).sum()
    e = pd.DataFrame(np.nan_to_num(est[use]), columns=NUTRIENTS).groupby(days).sum()
    recs = []
    for nut in NUTRIENTS:
        ok = t[nut] > 0
        if ok.sum() < 5 or e[nut].sum() == 0:
            continue
        ratio = e.loc[ok, nut] / t.loc[ok, nut]
        recs.append({"nutrient": nut, "days": int(ok.sum()), "typical ratio (est/true)": ratio.median(),
                     "typical day error %": (ratio - 1).abs().median() * 100,
                     "period total error %": (e[nut].sum() / t[nut].sum() - 1) * 100})
    out = pd.DataFrame(recs)
    out.attrs["rows"] = int(use.sum())
    out.attrs["kcal"] = float(np.nansum(truth[use][:, B.IDX[E]]))
    return out


def write(b, out: pd.DataFrame) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "output", "report.md")
    daily = b.daily.set_index("Day")
    L: List[str] = []
    days = sorted(out["Day"].unique())
    L.append("# Cronometer servings augmentation - run report\n")
    L.append(f"- Diary rows: **{len(out)}** over **{len(days)}** logged days ({days[0]} to {days[-1]}), "
             f"{out['Food Name'].nunique()} distinct foods.")
    exact = out.assign(ok=out["kcal_src"].isin(["export", "pdf"])).groupby("Day")["ok"].all()
    L.append(f"- Days with Cronometer's own calories for every entry (old export or printed diary): **{int(exact.sum())}**.")
    missing = sorted(set(b.parsed.unloaded_days) & set(days))
    not_in_pdf = sorted(d for d in days if d > "2025-12-31" and not exact[d])
    if not_in_pdf:
        L.append(f"- **{len(not_in_pdf)} days need a printed-diary PDF** (still \"Loading...\" or not exported) - "
                 "their per-entry calories are partly estimated. Re-print them into `recent_diary/` and re-run:")
        L.append("  " + ", ".join(not_in_pdf))
    L.append("")

    # --- coverage ---------------------------------------------------------------------------
    L.append("## Where each row's numbers came from\n")
    tot_k = out[E].fillna(0).sum()
    g = out.assign(k=out[E].fillna(0)).groupby("grade").agg(rows=("k", "size"), kcal=("k", "sum")).reset_index()
    g["share of calories"] = (g["kcal"] / tot_k * 100).map("{:.1f}%".format)
    g["meaning"] = g["grade"].map(GRADES)
    g["kcal"] = g["kcal"].round(0).astype(int)
    L.append(_table(g[["grade", "rows", "kcal", "share of calories", "meaning"]]))
    L.append("")
    new = out[out["Day"] > "2025-12-31"]
    gn = new.assign(k=new[E].fillna(0)).groupby("grade")["k"].sum()
    L.append("Since February 2026 only: " + ", ".join(f"{k} {v / gn.sum() * 100:.0f}%" for k, v in gn.items()) + " of calories.\n")

    # --- reconciliation with Cronometer's daily totals ------------------------------------------
    L.append("## Do the rows add up to Cronometer's daily totals?\n")
    L.append("Energy and the three macros are the columns Cronometer has for every food, so the augmented rows "
             "should reproduce its daily totals. (Micronutrients should come out *higher* - that is the point.)\n")
    day = out.groupby("Day")[NUTRIENTS].sum(min_count=1)
    recs = []
    for label, sel in (("old-export days (2025)", [d for d in days if d <= "2025-12-31"]),
                       ("2026, entry calories from PDF", [d for d in days if d > "2025-12-31" and exact[d]]),
                       ("2026, no PDF for the day", not_in_pdf)):
        if not sel:
            continue
        for nut in (E, P, NET, F):
            c = pd.to_numeric(daily.loc[sel, nut], errors="coerce")
            a = day.loc[sel, nut]
            err = (a - c)
            recs.append({"days": label, "n": len(sel), "nutrient": nut, "Cronometer mean": c.mean(), "augmented mean": a.mean(),
                         "typical day error": err.abs().median(), "days within 5%": f"{((err.abs() / c.replace(0, np.nan)) < 0.05).mean() * 100:.0f}%"})
    L.append(_table(pd.DataFrame(recs), "{:.1f}"))
    L.append("")

    # --- what augmentation changes ------------------------------------------------------------
    L.append("## What changes: Cronometer's daily average vs augmented\n")
    L.append("Average per logged day. Cronometer's figure counts a nutrient as zero for any food whose record lacks it; "
             "the augmented figure fills those gaps.\n")
    recs = []
    for nut in [E, P, C, F] + KEY:
        if nut not in daily.columns:
            continue
        for label, sel in (("2025", [d for d in days if d <= "2025-12-31"]), ("2026", [d for d in days if d > "2025-12-31"])):
            c = pd.to_numeric(daily.loc[sel, nut], errors="coerce").mean()
            a = day.loc[sel, nut].mean()
            recs.append({"nutrient": nut, "period": label, "Cronometer": c, "augmented": a,
                         "change": f"{(a / c - 1) * 100:+.0f}%" if c else ""})
    L.append(_table(pd.DataFrame(recs), "{:.1f}"))
    L.append("")

    # --- hold-out accuracy --------------------------------------------------------------------
    try:
        ho = holdout(b)
        L.append("## How accurate is a reference match? (hold-out test)\n")
        L.append(f"{ho.attrs['rows']} entries from spring 2025 whose full Cronometer record is known were hidden and "
                 "re-estimated with the **automatic** matcher (hand-curated matches should do at least as well), "
                 "scaled to each entry's calories exactly as unknown foods are. Day totals over those entries, estimate vs truth:\n")
        show = ho[ho["nutrient"].isin([P, C, F, "Water (g)"] + KEY + ["Manganese (mg)", "Phosphorus (mg)", "Copper (mg)",
                                      "Selenium (µg)", "B1 (Thiamine) (mg)", "B2 (Riboflavin) (mg)", "B3 (Niacin) (mg)",
                                      "B6 (Pyridoxine) (mg)", "Omega-6 (g)", "Monounsaturated (g)", "Polyunsaturated (g)",
                                      "Leucine (g)", "Lysine (g)", "Methionine (g)"])]
        L.append(_table(show, "{:.2f}"))
        L.append("\nRead \"typical day error\" as the uncertainty of the *imputed part* of a day's total for that nutrient; "
                 "the part that comes straight from Cronometer has none.\n")
        L.append("Caffeine is the outlier: the automatic matcher under-reads brewed tea by about half (Cronometer's tea "
                 "entries are stronger than the USDA/UK ones). That is why every tea, matcha, kombucha and chocolate item in the "
                 "diary was matched by hand or set from Cronometer's own daily totals (`data/labels.csv`) rather than left to the matcher.\n")
    except Exception as exc:                                  # the report should never block the data
        L.append(f"_Hold-out test skipped: {exc}_\n")

    # --- macro multipliers ---------------------------------------------------------------------
    ms = getattr(b, "macro_scale", pd.DataFrame())
    if len(ms):
        L.append("## Macro calibration\n")
        L.append(f"{len(ms)} reference-matched foods had their protein / net carbs / fat scaled so meals (printed diary) "
                 "and days (daily summary) add up. Median multipliers: "
                 f"protein {ms['protein_x'].median():.2f}, net carbs {ms['net_carbs_x'].median():.2f}, fat {ms['fat_x'].median():.2f}. "
                 "Large corrections flag a poor match - worth a look in `food_resolution.csv`:\n")
        kc = out.groupby("Food Name")[E].sum()
        big = ms.assign(kcal=kc.reindex(ms.index)).copy()
        big["drift"] = (np.log(big[["protein_x", "net_carbs_x", "fat_x"]]).abs()).max(axis=1)
        big = big[(big["drift"] > np.log(1.6)) & (big["kcal"] > 300)].sort_values("kcal", ascending=False).head(15)
        if len(big):
            L.append(_table(big.reset_index().rename(columns={"index": "food"})[["food", "kcal", "protein_x", "net_carbs_x", "fat_x"]], "{:.2f}"))
        L.append("")

    # --- to-do list ----------------------------------------------------------------------------
    L.append("## Biggest remaining soft spots\n")
    weak = out[out["grade"].isin(["D", "E"])].groupby("Food Name").agg(rows=("Day", "size"), kcal=(E, "sum"),
                                                                        grade=("grade", "first"), match=("match", "first"))
    weak = weak.sort_values("kcal", ascending=False).head(25).reset_index()
    weak["kcal"] = weak["kcal"].round(0)
    weak["match"] = weak["match"].str.slice(0, 90)
    L.append(_table(weak.rename(columns={"Food Name": "food"}), "{:.0f}"))
    L.append("\nImprove any of these by adding a line to `data/curation.tsv` (then run `curate.py` and `build.py`), "
             "a label to `data/labels.csv`, or a recipe to `data/recipes.yaml`.\n")

    # --- assumptions ---------------------------------------------------------------------------
    L.append("## Assumptions worth knowing about\n")
    lab = os.path.join(here, "data", "labels.csv")
    if os.path.exists(lab):
        with open(lab, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(line for line in fh if not line.lstrip().startswith("#")):
                if "ASSUMPTION" in (row.get("note") or ""):
                    L.append(f"- **{row['food']}** - {row['nutrient']} {row['value']} per {row['unit']}: {row['note'].replace('ASSUMPTION: ', '')}")
    L.append("- **Added sugars** and (mostly) **starch** are only present where Cronometer supplied them; the public tables don't carry added sugars.")
    L.append("- **Glycine powder** is counted the way Cronometer counts it: calories, no protein.")
    L.append("- Reference matches are scaled to the entry's *calories*, so a leaner or fattier real product shifts every nutrient proportionally.")
    for note in b.notes[:15]:
        L.append(f"- note: {note}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    return path
