"""Reference food-composition tables, unified to Cronometer's export columns.

Four public datasets (see ``fetch_reference.sh`` for where they come from)
are read straight out of their zip/xlsx files and merged into one table of
nutrients per 100 g, using the same column names as Cronometer's detailed
servings export:

    sr:<fdc_id>      USDA SR Legacy (2018)   generic foods; has amino acids
    fndds:<code>     USDA FNDDS 2021-2023    mixed dishes; no blanks, but no
                                             Mn / B5 / starch / trans / amino
                                             acids - those are rebuilt here
                                             from each food's SR ingredients
    ff:<fdc_id>      USDA Foundation Foods   small, recent analytical set
    cofid:<code>     UK McCance & Widdowson  UK/Irish foods; no caffeine or
                                             amino acids

Choline and iodine ride alongside (``EXTRA``): no table has both, so each
food borrows the one it lacks from its closest analogue in another table.

``load()`` caches the merged table next to the raw files; it rebuilds itself
when ``data/reference_extras.tsv`` changes, or delete ``data/reference/_cache``.
"""
from __future__ import annotations

import io
import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, "data", "reference")
CACHE_DIR = os.path.join(REF_DIR, "_cache")

SR_ZIP = os.path.join(REF_DIR, "usda_sr_legacy", "FoodData_Central_sr_legacy_food_csv_2018-04.zip")
FNDDS_ZIP = os.path.join(REF_DIR, "usda_fndds", "FoodData_Central_survey_food_csv_2024-10-31.zip")
FF_ZIP = os.path.join(REF_DIR, "usda_foundation", "FoodData_Central_foundation_food_json_2025-04-24.zip")
COFID_XLSX = os.path.join(REF_DIR, "cofid", "McCance_Widdowsons_Composition_of_Foods_Integrated_Dataset_2021.xlsx")

# Cronometer's detailed servings export, in its column order.
NUTRIENTS = [
    "Energy (kcal)", "Alcohol (g)", "Caffeine (mg)", "Water (g)",
    "B1 (Thiamine) (mg)", "B2 (Riboflavin) (mg)", "B3 (Niacin) (mg)", "B5 (Pantothenic Acid) (mg)",
    "B6 (Pyridoxine) (mg)", "B12 (Cobalamin) (µg)", "Folate (µg)", "Vitamin A (µg)", "Vitamin C (mg)",
    "Vitamin D (IU)", "Vitamin E (mg)", "Vitamin K (µg)",
    "Calcium (mg)", "Copper (mg)", "Iron (mg)", "Magnesium (mg)", "Manganese (mg)", "Phosphorus (mg)",
    "Potassium (mg)", "Selenium (µg)", "Sodium (mg)", "Zinc (mg)",
    "Carbs (g)", "Fiber (g)", "Starch (g)", "Sugars (g)", "Added Sugars (g)", "Net Carbs (g)",
    "Fat (g)", "Cholesterol (mg)", "Monounsaturated (g)", "Polyunsaturated (g)", "Saturated (g)",
    "Trans-Fats (g)", "Omega-3 (g)", "Omega-6 (g)",
    "Cystine (g)", "Histidine (g)", "Isoleucine (g)", "Leucine (g)", "Lysine (g)", "Methionine (g)",
    "Phenylalanine (g)", "Protein (g)", "Threonine (g)", "Tryptophan (g)", "Tyrosine (g)", "Valine (g)",
]
AMINO = ["Cystine (g)", "Histidine (g)", "Isoleucine (g)", "Leucine (g)", "Lysine (g)", "Methionine (g)",
         "Phenylalanine (g)", "Threonine (g)", "Tryptophan (g)", "Tyrosine (g)", "Valine (g)"]
# Nutrients Cronometer's servings export never carried.  They ride alongside the
# 52 columns above (never inside them, so the old layout stays intact).  No single
# table has both: choline is measured in the USDA tables, iodine in the UK one, so
# each reference food borrows the one it lacks from its closest analogue (see
# ``_impute_extras``); ``<nutrient> from`` records where each value came from.
EXTRA = ["Choline (mg)", "Iodine (µg)"]
EXTRA_FROM = [c + " from" for c in EXTRA]
FDC_EXTRA_NUTRIENTS = {1180: "Choline (mg)", 1100: "Iodine (µg)"}

# FDC nutrient id -> Cronometer column (1:1 mappings).
FDC_DIRECT = {
    1008: "Energy (kcal)", 1018: "Alcohol (g)", 1057: "Caffeine (mg)", 1051: "Water (g)",
    1165: "B1 (Thiamine) (mg)", 1166: "B2 (Riboflavin) (mg)", 1167: "B3 (Niacin) (mg)",
    1170: "B5 (Pantothenic Acid) (mg)", 1175: "B6 (Pyridoxine) (mg)", 1178: "B12 (Cobalamin) (µg)",
    1190: "Folate (µg)",                  # DFE, which is what Cronometer reports
    1106: "Vitamin A (µg)",               # RAE
    1162: "Vitamin C (mg)", 1109: "Vitamin E (mg)", 1185: "Vitamin K (µg)",
    1087: "Calcium (mg)", 1098: "Copper (mg)", 1089: "Iron (mg)", 1090: "Magnesium (mg)",
    1101: "Manganese (mg)", 1091: "Phosphorus (mg)", 1092: "Potassium (mg)", 1103: "Selenium (µg)",
    1093: "Sodium (mg)", 1095: "Zinc (mg)",
    1005: "Carbs (g)", 1079: "Fiber (g)", 1009: "Starch (g)", 2000: "Sugars (g)", 1235: "Added Sugars (g)",
    1004: "Fat (g)", 1253: "Cholesterol (mg)", 1292: "Monounsaturated (g)", 1293: "Polyunsaturated (g)",
    1258: "Saturated (g)", 1257: "Trans-Fats (g)",
    1216: "Cystine (g)", 1221: "Histidine (g)", 1212: "Isoleucine (g)", 1213: "Leucine (g)",
    1214: "Lysine (g)", 1215: "Methionine (g)", 1217: "Phenylalanine (g)", 1003: "Protein (g)",
    1211: "Threonine (g)", 1210: "Tryptophan (g)", 1218: "Tyrosine (g)", 1219: "Valine (g)",
}
# Extra ids needed to derive columns.
FDC_EXTRA = {
    1114: "_vitd_ug", 1110: "_vitd_iu", 1177: "_folate_total", 1063: "_sugars_alt",
    1404: "_ala", 1270: "_c18_3", 1321: "_gla", 1278: "_epa", 1280: "_dpa", 1272: "_dha", 1276: "_c18_4",
    1405: "_c20_3n3", 1316: "_la", 1269: "_c18_2", 1311: "_cla", 1271: "_c20_4", 1406: "_aa_n6",
    1313: "_c20_2n6", 2047: "_kcal_atwater_general", 2048: "_kcal_atwater_specific",
}
# Columns FNDDS does not carry; rebuilt from SR ingredient lists.
FNDDS_MISSING = ["Manganese (mg)", "B5 (Pantothenic Acid) (mg)", "Starch (g)", "Trans-Fats (g)"] + AMINO


def _zip_csv(z: zipfile.ZipFile, name: str, **kw) -> pd.DataFrame:
    member = next(n for n in z.namelist() if n.endswith("/" + name) or n == name)
    return pd.read_csv(io.BytesIO(z.read(member)), **kw)


def _derive(wide: pd.DataFrame) -> pd.DataFrame:
    """Fill the derived Cronometer columns from the raw FDC ones."""
    def col(name):
        return wide[name] if name in wide.columns else pd.Series(np.nan, index=wide.index)

    out = pd.DataFrame(index=wide.index)
    for c in NUTRIENTS + EXTRA:
        out[c] = col(c)
    out["Energy (kcal)"] = out["Energy (kcal)"].fillna(col("_kcal_atwater_specific")).fillna(col("_kcal_atwater_general"))
    out["Vitamin D (IU)"] = col("_vitd_iu").fillna(col("_vitd_ug") * 40.0)
    out["Folate (µg)"] = out["Folate (µg)"].fillna(col("_folate_total"))
    out["Sugars (g)"] = out["Sugars (g)"].fillna(col("_sugars_alt"))
    # n-3: ALA + EPA + DPA + DHA (+ 18:4, 20:3 n-3 where reported)
    ala = col("_ala").fillna(col("_c18_3") - col("_gla").fillna(0))
    n3_parts = pd.concat([ala, col("_epa"), col("_dpa"), col("_dha"), col("_c18_4"), col("_c20_3n3")], axis=1)
    out["Omega-3 (g)"] = n3_parts.sum(axis=1, min_count=1)
    # n-6: LA + AA (+ GLA, 20:2 n-6 where reported)
    la = col("_la").fillna(col("_c18_2") - col("_cla").fillna(0))
    aa = col("_aa_n6").fillna(col("_c20_4"))
    n6_parts = pd.concat([la, aa, col("_gla"), col("_c20_2n6")], axis=1)
    out["Omega-6 (g)"] = n6_parts.sum(axis=1, min_count=1)
    out["Net Carbs (g)"] = (out["Carbs (g)"] - out["Fiber (g)"].fillna(0)).clip(lower=0)
    return out


def _fdc_wide(food_nutrient: pd.DataFrame) -> pd.DataFrame:
    keep = {**FDC_DIRECT, **FDC_EXTRA, **FDC_EXTRA_NUTRIENTS}
    fn = food_nutrient[food_nutrient["nutrient_id"].isin(keep)].copy()
    fn["col"] = fn["nutrient_id"].map(keep)
    wide = fn.pivot_table(index="fdc_id", columns="col", values="amount", aggfunc="first")
    return wide


def _load_sr() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    z = zipfile.ZipFile(SR_ZIP)
    food = _zip_csv(z, "food.csv")
    cat = _zip_csv(z, "food_category.csv").set_index("id")["description"]
    ndb = _zip_csv(z, "sr_legacy_food.csv")
    fn = _zip_csv(z, "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
    wide = _derive(_fdc_wide(fn))
    foods = food.set_index("fdc_id")[["description", "food_category_id"]].join(wide, how="left")
    foods["group"] = foods["food_category_id"].map(cat)
    foods = foods.drop(columns="food_category_id").rename(columns={"description": "name"})
    foods["source"] = "sr"
    foods["ref"] = ["sr:%d" % i for i in foods.index]
    port = _zip_csv(z, "food_portion.csv")
    port["desc"] = (port["amount"].fillna(1).map(lambda a: ("%g" % a)) + " " + port["modifier"].fillna("")).str.strip()
    port["ref"] = ["sr:%d" % i for i in port["fdc_id"]]
    ndb_map = ndb.set_index("NDB_number")["fdc_id"]
    return foods.reset_index(drop=True), port[["ref", "desc", "gram_weight"]], ndb_map


def _load_fndds(sr_foods: pd.DataFrame, ndb_map: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    z = zipfile.ZipFile(FNDDS_ZIP)
    food = _zip_csv(z, "food.csv")
    nutr = _zip_csv(z, "nutrient.csv")
    # FNDDS keys nutrients by legacy number; several ids can share one number,
    # so prefer the ids this module knows about.
    known = {**FDC_DIRECT, **FDC_EXTRA, **FDC_EXTRA_NUTRIENTS}
    nbr_to_id: Dict[int, int] = {}
    for i, n in zip(nutr["id"], nutr["nutrient_nbr"]):
        if pd.isna(n):
            continue
        n = int(float(n))
        if n not in nbr_to_id or int(i) in known:
            nbr_to_id[n] = int(i)
    fn = _zip_csv(z, "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
    fn["nutrient_id"] = fn["nutrient_id"].map(lambda n: nbr_to_id.get(int(n), int(n)))
    wide = _derive(_fdc_wide(fn))
    sf = _zip_csv(z, "survey_fndds_food.csv").set_index("fdc_id")
    try:
        wcat = _zip_csv(z, "wweia_food_category.csv")
        wcat = wcat.set_index(wcat.columns[0])[wcat.columns[1]]
    except Exception:
        wcat = pd.Series(dtype=object)
    foods = food.set_index("fdc_id")[["description"]].join(wide, how="left").join(sf[["food_code", "wweia_category_number"]])
    foods["group"] = foods["wweia_category_number"].map(wcat)
    foods = foods.rename(columns={"description": "name"})
    foods["source"] = "fndds"
    foods["ref"] = ["fndds:%d" % c for c in foods["food_code"]]

    # Rebuild the columns FNDDS lacks from each food's ingredient list.
    inp = _zip_csv(z, "input_food.csv")
    code_to_fdc = {int(c): int(i) for i, c in zip(foods.index, foods["food_code"])}
    sr_by_fdc = sr_foods.assign(_fdc=sr_foods["ref"].str[3:].astype(int)).set_index("_fdc")
    cols = FNDDS_MISSING + ["Iodine (µg)", "Protein (g)", "Carbs (g)", "Fat (g)", "Energy (kcal)"]
    memo: Dict[int, Optional[pd.Series]] = {}

    def per100(fdc_id: int, depth: int = 0) -> Optional[pd.Series]:
        """Ingredient-weighted mean per 100 g of ingredients, or None."""
        if fdc_id in memo:
            return memo[fdc_id]
        memo[fdc_id] = None
        rows = inp[inp["fdc_id"] == fdc_id]
        total_w = 0.0
        acc = pd.Series(0.0, index=cols)
        seen = pd.Series(0.0, index=cols)      # ingredient weight that had a value
        for code, grams in zip(rows["sr_code"], rows["gram_weight"]):
            if not grams or pd.isna(grams) or pd.isna(code):
                continue
            code = int(code)
            vec = None
            if code in ndb_map.index:
                f = int(ndb_map.loc[code])
                if f in sr_by_fdc.index:
                    vec = sr_by_fdc.loc[f, cols].astype(float)
            elif code in code_to_fdc and depth < 4:
                vec = per100(code_to_fdc[code], depth + 1)
            total_w += grams
            if vec is None:
                continue
            ok = vec.notna()
            acc[ok] += vec[ok] * grams / 100.0
            seen[ok] += grams
        if total_w <= 0:
            return None
        out = (acc / total_w * 100.0).where(seen >= 0.5 * total_w)   # need half the recipe covered
        memo[fdc_id] = out
        return out

    by_fdc = inp.groupby("fdc_id")
    ing = {fdc: per100(int(fdc)) for fdc in by_fdc.groups}
    for fdc, vec in ing.items():
        if vec is None or fdc not in foods.index:
            continue
        # Ingredients are raw-weight; rescale to the finished dish using the
        # macro that carries each nutrient (protein for amino acids, etc.).
        def scale(key):
            a, b = foods.at[fdc, key], vec[key]
            return float(a) / float(b) if pd.notna(a) and pd.notna(b) and b > 0.5 else np.nan
        s_prot, s_carb, s_fat, s_kcal = scale("Protein (g)"), scale("Carbs (g)"), scale("Fat (g)"), scale("Energy (kcal)")
        for c in AMINO:
            if pd.notna(vec[c]) and pd.notna(s_prot):
                foods.at[fdc, c] = vec[c] * s_prot
        if pd.notna(vec["Starch (g)"]) and pd.notna(s_carb):
            foods.at[fdc, "Starch (g)"] = vec["Starch (g)"] * s_carb
        if pd.notna(vec["Trans-Fats (g)"]) and pd.notna(s_fat):
            foods.at[fdc, "Trans-Fats (g)"] = vec["Trans-Fats (g)"] * s_fat
        for c in ("Manganese (mg)", "B5 (Pantothenic Acid) (mg)", "Iodine (µg)"):
            if pd.notna(vec[c]) and pd.notna(s_kcal):
                foods.at[fdc, c] = vec[c] * s_kcal
    port = _zip_csv(z, "food_portion.csv")
    port = port[port["gram_weight"] > 0].copy()
    port["ref"] = port["fdc_id"].map(foods["ref"])
    port = port.rename(columns={"portion_description": "desc"})
    foods = foods.drop(columns=["food_code", "wweia_category_number"])
    return foods.reset_index(drop=True), port[["ref", "desc", "gram_weight"]]


def _load_ff() -> Tuple[pd.DataFrame, pd.DataFrame]:
    z = zipfile.ZipFile(FF_ZIP)
    data = json.loads(z.read(z.namelist()[0]))["FoundationFoods"]
    keep = {**FDC_DIRECT, **FDC_EXTRA, **FDC_EXTRA_NUTRIENTS}
    rows, ports = [], []
    for f in data:
        rec = {"ref": "ff:%d" % f["fdcId"], "name": f["description"], "source": "ff",
               "group": (f.get("foodCategory") or {}).get("description")}
        for n in f.get("foodNutrients", []):
            nid = (n.get("nutrient") or {}).get("id")
            if nid in keep and n.get("amount") is not None:
                rec.setdefault(keep[nid], n["amount"])
        rows.append(rec)
        for p in f.get("foodPortions", []):
            if p.get("gramWeight"):
                unit = (p.get("measureUnit") or {}).get("name") or ""
                desc = " ".join(str(x) for x in [p.get("amount") or 1, unit if unit != "undetermined" else "", p.get("modifier") or ""] if x != "")
                ports.append({"ref": rec["ref"], "desc": desc.strip(), "gram_weight": p["gramWeight"]})
    raw = pd.DataFrame(rows)
    wide = _derive(raw.drop(columns=["ref", "name", "source", "group"]))
    foods = pd.concat([raw[["ref", "name", "source", "group"]], wide], axis=1)
    return foods, pd.DataFrame(ports, columns=["ref", "desc", "gram_weight"])


_XNS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _xlsx_sheets(path: str, wanted: List[str]) -> Dict[str, pd.DataFrame]:
    """Minimal .xlsx reader (no openpyxl needed): first row is the header."""
    z = zipfile.ZipFile(path)
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    strings = ["".join(t.text or "" for t in si.iter("{%s}t" % _XNS["m"]))
               for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
    out = {}
    for s in wb.find("m:sheets", _XNS):
        name = s.get("name")
        if name not in wanted:
            continue
        root = ET.fromstring(z.read("xl/" + rels[s.get("{%s}id" % _XNS["r"])]))
        table = []
        for row in root.iter("{%s}row" % _XNS["m"]):
            cells = {}
            for c in row:
                colname = re.match(r"[A-Z]+", c.get("r")).group(0)
                v = c.find("m:v", _XNS)
                if v is None:
                    continue
                cells[colname] = strings[int(v.text)] if c.get("t") == "s" else v.text
            table.append(cells)
        header = table[0]
        frame = pd.DataFrame(table[3:])          # rows 2-3 are code / long-name rows
        frame = frame.rename(columns={k: str(v).strip() for k, v in header.items()})
        out[name] = frame
    return out


def _cofid_num(v) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().strip("()[]")
    if s in ("", "N", "n"):
        return np.nan
    if s.lower() in ("tr", "trace"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def _load_cofid() -> pd.DataFrame:
    sheets = _xlsx_sheets(COFID_XLSX, ["1.3 Proximates", "1.4 Inorganics", "1.5 Vitamins"])
    prox, inorg, vit = sheets["1.3 Proximates"], sheets["1.4 Inorganics"], sheets["1.5 Vitamins"]
    inorg = inorg.rename(columns={inorg.columns[0]: "Food Code"})
    for frame in (prox, inorg, vit):
        frame.dropna(subset=["Food Code"], inplace=True)
        frame.set_index("Food Code", inplace=True)
    n = lambda frame, col: frame[col].map(_cofid_num) if col in frame.columns else np.nan
    out = pd.DataFrame(index=prox.index)
    out["name"] = prox["Food Name"]
    out["group"] = prox["Group"]
    out["Energy (kcal)"] = n(prox, "Energy (kcal) (kcal)")
    out["Alcohol (g)"] = n(prox, "Alcohol (g)").fillna(0)
    out["Water (g)"] = n(prox, "Water (g)")
    out["Protein (g)"] = n(prox, "Protein (g)")
    out["Fat (g)"] = n(prox, "Fat (g)")
    fibre = n(prox, "AOAC fibre (g)").fillna(n(prox, "NSP (g)") * 1.33)   # AOAC reads ~1/3 higher than Englyst NSP
    avail = n(prox, "Carbohydrate (g)")         # available carbohydrate (excludes fibre)
    out["Fiber (g)"] = fibre
    out["Net Carbs (g)"] = avail
    out["Carbs (g)"] = avail + fibre.fillna(0)
    out["Starch (g)"] = n(prox, "Starch (g)")
    out["Sugars (g)"] = n(prox, "Total sugars (g)")
    out["Saturated (g)"] = n(prox, "Satd FA /100g fd (g)")
    out["Monounsaturated (g)"] = n(prox, "Mono FA /100g food (g)")
    out["Polyunsaturated (g)"] = n(prox, "Poly FA /100g food (g)")
    out["Trans-Fats (g)"] = n(prox, "Trans FAs /100g food (g)")
    out["Omega-3 (g)"] = n(prox, "n-3 poly /100g food (g)")
    out["Omega-6 (g)"] = n(prox, "n-6 poly /100g food (g)")
    out["Cholesterol (mg)"] = n(prox, "Cholesterol (mg)")
    for src, dst in [("Sodium (mg)", "Sodium (mg)"), ("Potassium (mg)", "Potassium (mg)"), ("Calcium (mg)", "Calcium (mg)"),
                     ("Magnesium (mg)", "Magnesium (mg)"), ("Phosphorus (mg)", "Phosphorus (mg)"), ("Iron (mg)", "Iron (mg)"),
                     ("Copper (mg)", "Copper (mg)"), ("Zinc (mg)", "Zinc (mg)"), ("Manganese (mg)", "Manganese (mg)"),
                     ("Selenium (µg)", "Selenium (µg)")]:
        out[dst] = n(inorg, src).reindex(out.index)
    for src, dst in [("Retinol Equivalent (µg)", "Vitamin A (µg)"), ("Vitamin E (mg)", "Vitamin E (mg)"),
                     ("Vitamin K1 (µg)", "Vitamin K (µg)"), ("Thiamin (mg)", "B1 (Thiamine) (mg)"),
                     ("Riboflavin (mg)", "B2 (Riboflavin) (mg)"), ("Niacin (mg)", "B3 (Niacin) (mg)"),
                     ("Vitamin B6 (mg)", "B6 (Pyridoxine) (mg)"), ("Vitamin B12 (µg)", "B12 (Cobalamin) (µg)"),
                     ("Folate (µg)", "Folate (µg)"), ("Pantothenate (mg)", "B5 (Pantothenic Acid) (mg)"),
                     ("Vitamin C (mg)", "Vitamin C (mg)")]:
        out[dst] = n(vit, src).reindex(out.index)
    out["Vitamin D (IU)"] = (n(vit, "Vitamin D (µg)") * 40.0).reindex(out.index)
    out["Iodine (µg)"] = n(inorg, "Iodine (µg)").reindex(out.index)      # "N" (not determined) stays blank
    for c in NUTRIENTS + EXTRA:
        if c not in out.columns:
            out[c] = np.nan
    out["source"] = "cofid"
    out["ref"] = ["cofid:%s" % c for c in out.index]
    return out.reset_index(drop=True)


# --- coarse food classes -----------------------------------------------------
# Cronometer's Category column uses the USDA SR food-group names.  Mapping all
# three reference sources onto the same coarse classes lets the matcher prefer
# candidates of the right kind (a bread should not match "meat loaf").

SR_CLASS = {
    "Dairy and Egg Products": "dairy", "Vegetables and Vegetable Products": "veg", "Fruits and Fruit Juices": "fruit",
    "Beverages": "beverage", "Sweets": "sweet", "Meals, Entrees, and Side Dishes": "mixed", "Fast Foods": "mixed",
    "Restaurant Foods": "mixed", "Fats and Oils": "fat", "Nut and Seed Products": "nut", "Breakfast Cereals": "cereal",
    "Baked Products": "baked", "Snacks": "snack", "Soups, Sauces, and Gravies": "soup_sauce",
    "Cereal Grains and Pasta": "grain", "Finfish and Shellfish Products": "fish",
    "Legumes and Legume Products": "legume", "Poultry Products": "poultry", "Beef Products": "meat",
    "Pork Products": "meat", "Lamb, Veal, and Game Products": "meat", "Sausages and Luncheon Meats": "sausage",
    "Spices and Herbs": "spice", "Baby Foods": "baby", "American Indian/Alaska Native Foods": "other",
}
_FNDDS_RULES = [            # first match wins
    ("baby", r"^Baby|^Formula"), ("alcohol", r"Liquor|^Beer|^Wine"),
    ("mixed", r"mixed dishes|sandwich|Burgers|^Pizza|Burritos|Nachos|Egg rolls|Stir-fry|Fried rice|Macaroni and cheese|Turnovers|Vegetable dishes|legume dishes"),
    ("soup_sauce", r"Soups|sauces|condiments|Dips, gravies"),
    ("fruit", r"juice|fruits|Apples|Bananas|Grapes|Melons|Peaches|Pears|Pineapple|Strawberries|berries|Mango"),
    ("beverage", r"Coffee|^Tea|drinks|water|Smoothies|Nutritional beverages|Plant-based milk|Protein and nutritional"),
    ("egg", r"Eggs and omelets"),
    ("dairy", r"Milk|Cheese|[Yy]ogurt|Cream|Ice cream|Pudding|cheese"),
    ("fish", r"Fish|Shellfish"), ("sausage", r"Sausages|Frankfurters|Cold cuts|Bacon"),
    ("poultry", r"Chicken|Turkey"), ("meat", r"Beef|Pork|Lamb|Liver|beef"),
    ("legume", r"Beans, peas|Soy and meat"), ("nut", r"Nuts and seeds"),
    ("snack", r"chips|Popcorn|Pretzels|Cereal bars|Nutrition bars"),
    ("cereal", r"Ready-to-eat cereal|Oatmeal|Grits"),
    ("baked", r"breads|Rolls and buns|Bagels|Biscuits|Tortillas|Pancakes|Doughnuts|Cakes and pies|Cookies|Crackers|crackers"),
    ("grain", r"^Rice$|Pasta, noodles"),
    ("sweet", r"Candy|Sugars|Jams|Gelatins|Sugar substitutes"),
    ("fat", r"Butter|Margarine|Salad dressings|Mayonnaise"),
    ("veg", r"vegetables|potatoes|Carrots|Broccoli|Spinach|Lettuce|Cabbage|Onions|Tomatoes|^Corn|String beans|Coleslaw|Olives|Vegetable"),
]
_COFID_RULES = [            # longest prefix first
    ("AA", "grain"), ("AC", "grain"), ("AD", "grain"), ("AE", "mixed"), ("AB", "mixed"), ("AT", "mixed"), ("AI", "cereal"),
    ("AK", "baby"), ("AS", "sweet"), ("A", "baked"),
    ("BP", "sweet"), ("BR", "sweet"), ("B", "dairy"), ("C", "egg"),
    ("DB", "legume"), ("DR", "mixed"), ("D", "veg"), ("F", "fruit"), ("G", "nut"), ("H", "spice"), ("J", "fish"),
    ("MR", "mixed"), ("MC", "poultry"), ("MI", "sausage"), ("MG", "sausage"), ("MB", "sausage"), ("M", "meat"),
    ("O", "fat"), ("P", "beverage"), ("Q", "alcohol"), ("SN", "snack"), ("S", "sweet"), ("W", "soup_sauce"),
]
# Cronometer Category -> classes a good match may belong to (absent = no preference)
CATEGORY_CLASSES = {
    "Dairy and Egg Products": {"dairy", "egg"}, "Vegetables and Vegetable Products": {"veg"},
    "Fruits and Fruit Juices": {"fruit"}, "Beverages": {"beverage", "alcohol", "fruit"}, "Sweets": {"sweet", "baked"},
    "Fats and Oils": {"fat"}, "Nut and Seed Products": {"nut"}, "Breakfast Cereals": {"cereal"},
    "Baked Products": {"baked"}, "Snacks": {"snack", "sweet", "baked", "nut"},
    "Soups, Sauces, and Gravies": {"soup_sauce"}, "Cereal Grains and Pasta": {"grain"},
    "Finfish and Shellfish Products": {"fish"}, "Legumes and Legume Products": {"legume"},
    "Poultry Products": {"poultry"}, "Beef Products": {"meat"}, "Pork Products": {"meat", "sausage"},
    "Lamb, Veal, and Game Products": {"meat"}, "Sausages and Luncheon Meats": {"sausage", "meat"},
    "Spices and Herbs": {"spice"},
}


def food_class(source: str, group) -> str:
    g = "" if group is None or (isinstance(group, float) and np.isnan(group)) else str(group)
    if source in ("sr", "ff"):
        return SR_CLASS.get(g, "other")
    if source == "fndds":
        for cls, pat in _FNDDS_RULES:
            if re.search(pat, g):
                return cls
        return "other"
    if source == "cofid":
        for prefix, cls in _COFID_RULES:
            if g.startswith(prefix):
                return cls
    return "other"


# --- choline and iodine: borrowing across tables ---------------------------------
# Which classes may stand in for one another when a value is borrowed.
_COMPAT = {
    "dairy": {"dairy", "egg", "fat"}, "egg": {"egg", "dairy", "mixed"}, "meat": {"meat", "sausage"}, "sausage": {"sausage", "meat"},
    "poultry": {"poultry"}, "fish": {"fish"}, "veg": {"veg"}, "legume": {"legume", "veg"}, "nut": {"nut"},
    "fruit": {"fruit", "beverage"}, "beverage": {"beverage", "alcohol", "fruit", "dairy"}, "alcohol": {"alcohol", "beverage"},
    "baked": {"baked", "sweet", "snack", "grain"}, "sweet": {"sweet", "baked"}, "snack": {"snack", "baked", "sweet", "nut", "veg"},
    "grain": {"grain", "cereal", "baked"}, "cereal": {"cereal", "grain"}, "fat": {"fat"}, "spice": {"spice", "veg"},
    "soup_sauce": {"soup_sauce", "mixed"},
}
# USDA names lead with the food group ("Fish, cod, ..."); the UK table leads with the food.
_GENERIC_HEAD = re.compile(r"^(fish|crustaceans|mollusks|beverages|snacks|candies|seeds|nuts|spices),\s*", re.I)
EXTRAS_TSV = os.path.join(HERE, "data", "reference_extras.tsv")
BORROW_MIN_SCORE = 0.25       # with the same leading word (after its 1.5x weight)
BORROW_OTHER_LEAD = 0.50      # with a different leading word


def _borrow(targets: pd.DataFrame, donors: pd.DataFrame, col: str) -> Tuple[np.ndarray, List[str]]:
    """``col`` for each target food, taken from its closest analogue among ``donors``.

    The analogue must be the same kind of food (``_COMPAT``) with a similar name
    and calorie density; its value is corrected for a different water content
    (dried vs fresh, raw vs cooked).  Without a convincing analogue the food
    gets the typical (median) value of its class.  Returns the values and,
    for each, where it came from (``~<ref>`` or ``typical <class>``)."""
    donors = donors[donors[col].notna() & donors["Energy (kcal)"].notna()].reset_index(drop=True)
    idx = Index(donors)
    dval = donors[col].to_numpy(dtype=float)
    dwater = donors["Water (g)"].to_numpy(dtype=float)
    dref = donors["ref"].to_numpy()
    typical = donors.groupby("cls")[col].median().to_dict()
    overall = float(np.median(dval))
    vals, how = [], []
    for name, kcal, cls, water in zip(targets["name"], targets["Energy (kcal)"], targets["cls"], targets["Water (g)"]):
        query = _GENERIC_HEAD.sub("", str(name))
        sim = idx._scores(query, kcal if pd.notna(kcal) and kcal > 0 else None, None, strict=True)
        allowed = _COMPAT.get(cls)
        if sim is not None and allowed:
            sim = np.where(np.isin(idx.cls, list(allowed)), sim, 0.0)
        i = -1
        if sim is not None:
            # The leading word names the food ("Haddock, ...", "Milk, ..."), so an analogue that leads
            # with the same word is trusted on a modest score; any other needs a strong one
            # (otherwise tap water borrows from "drinking chocolate").
            same_lead = idx._first_arr.get(tokens(query)[0])
            if same_lead is not None and 1.5 * sim[same_lead].max() >= BORROW_MIN_SCORE:
                i = int(same_lead[np.argmax(sim[same_lead])])
            elif sim.max() >= BORROW_OTHER_LEAD:
                i = int(np.argmax(sim))
        if i >= 0:
            v = dval[i]
            if pd.notna(water) and pd.notna(dwater[i]) and water < 99 and dwater[i] < 99:
                r = (100.0 - water) / (100.0 - dwater[i])
                if r < 0.8 or r > 1.25:
                    v *= float(np.clip(r, 1 / 3, 3.0))
            vals.append(v)
            how.append("~" + str(dref[i]))
        else:
            vals.append(typical.get(cls, overall))
            how.append("typical " + cls)
    return np.array(vals, dtype=float), how


def _fill_extra(frame: pd.DataFrame, donors: pd.DataFrame, col: str) -> None:
    """Fill the blanks of ``col`` in ``frame`` in place, recording provenance in ``<col> from``."""
    tag = col + " from"
    if tag not in frame.columns:
        frame[tag] = np.where(frame[col].notna(), "measured", "")
    blank = frame[col].isna() & frame["Energy (kcal)"].notna()
    if blank.any():
        vals, how = _borrow(frame[blank], donors, col)
        frame.loc[blank, col] = vals
        frame.loc[blank, tag] = how


def _extras_overrides() -> List[Tuple[str, str, str, str]]:
    """data/reference_extras.tsv: ref <TAB> nutrient <TAB> value per 100 g, or another ref <TAB> note."""
    rows = []
    if os.path.exists(EXTRAS_TSV):
        with open(EXTRAS_TSV, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = [p.strip() for p in line.rstrip("\n").split("\t")] + ["", ""]
                rows.append((parts[0], parts[1], parts[2], parts[3]))
    return rows


def _apply_overrides(frame: pd.DataFrame, lookup: Dict[str, pd.Series]) -> None:
    short = {c.rsplit(" (", 1)[0].lower(): c for c in EXTRA}
    pos = {r: i for i, r in zip(frame.index, frame["ref"])}
    for ref, nutrient, value, _note in _extras_overrides():
        col = short.get(nutrient.lower(), nutrient)
        if ref not in pos or col not in EXTRA:
            continue
        try:
            v, how = float(value), "set by hand"
        except ValueError:
            if value not in lookup or pd.isna(lookup[value][col]):
                continue
            v, how = float(lookup[value][col]), "=" + value
        frame.at[pos[ref], col] = v
        frame.at[pos[ref], col + " from"] = how


def build() -> Tuple[pd.DataFrame, pd.DataFrame]:
    sr, sr_port, ndb_map = _load_sr()
    ff, ff_port = _load_ff()
    cofid = _load_cofid()
    for f in (sr, ff, cofid):
        f["cls"] = [food_class(src, grp) for src, grp in zip(f["source"], f["group"])]
    choline, iodine = EXTRA
    # Iodine: measured in the UK table (and for a few US foods); everything else borrows.
    # US iodised salt is left out - salt on sale in Ireland and the UK is rarely iodised.
    iodine_donors = pd.concat([cofid, ff[~ff["name"].str.contains("iodized", case=False)]], ignore_index=True)
    lookup: Dict[str, pd.Series] = {}
    for f in (cofid, ff, sr):
        water = f["name"].str.contains(r"^(?:Beverages, )?water,", case=False) & f[iodine].isna()
        f.loc[water, iodine] = 0.0
        f[iodine + " from"] = np.where(water, "water", np.where(f[iodine].notna(), "measured", ""))
        _fill_extra(f, iodine_donors, iodine)
        lookup.update({r: row for r, row in zip(f["ref"], f[EXTRA].to_dict("records"))})
        _apply_overrides(f, lookup)
    fndds, fndds_port = _load_fndds(sr, ndb_map)          # mixed dishes: iodine summed over their ingredients
    fndds["cls"] = [food_class(src, grp) for src, grp in zip(fndds["source"], fndds["group"])]
    fndds[iodine + " from"] = np.where(fndds[iodine].notna(), "ingredients", "")
    _fill_extra(fndds, iodine_donors, iodine)
    # Choline: measured in the USDA tables only.
    fndds[choline + " from"] = np.where(fndds[choline].notna(), "measured", "")
    for f in (sr, ff, cofid):
        f[choline + " from"] = np.where(f[choline].notna(), "measured", "")
    choline_donors = pd.concat([sr[sr[choline].notna()], fndds[fndds[choline].notna()]], ignore_index=True)
    for f in (sr, ff, cofid, fndds):
        _fill_extra(f, choline_donors, choline)
    lookup = {}
    for f in (sr, fndds, ff, cofid):
        lookup.update({r: row for r, row in zip(f["ref"], f[EXTRA].to_dict("records"))})
    for f in (sr, fndds, ff, cofid):
        _apply_overrides(f, lookup)
    cols = ["ref", "source", "name", "group", "cls"] + NUTRIENTS + EXTRA + EXTRA_FROM
    foods = pd.concat([f[cols] for f in (sr, fndds, ff, cofid)], ignore_index=True)
    foods = foods.dropna(subset=["Energy (kcal)"]).reset_index(drop=True)
    portions = pd.concat([sr_port, fndds_port, ff_port], ignore_index=True)
    portions = portions.dropna(subset=["ref"]).reset_index(drop=True)
    return foods, portions


def _cache_stamp() -> str:
    """Changes whenever the hand corrections do, so the cache follows them."""
    import hashlib
    body = open(EXTRAS_TSV, "rb").read() if os.path.exists(EXTRAS_TSV) else b""
    return "extras-v1 " + hashlib.sha1(body).hexdigest()


def load(rebuild: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(foods per 100 g, portions) - cached after the first build."""
    foods_p = os.path.join(CACHE_DIR, "foods.pkl")
    ports_p = os.path.join(CACHE_DIR, "portions.pkl")
    stamp_p = os.path.join(CACHE_DIR, "stamp.txt")
    fresh = os.path.exists(stamp_p) and open(stamp_p).read() == _cache_stamp()
    if not rebuild and fresh and os.path.exists(foods_p) and os.path.exists(ports_p):
        return pd.read_pickle(foods_p), pd.read_pickle(ports_p)
    foods, portions = build()
    os.makedirs(CACHE_DIR, exist_ok=True)
    foods.to_pickle(foods_p)
    portions.to_pickle(ports_p)
    with open(stamp_p, "w") as fh:
        fh.write(_cache_stamp())
    return foods, portions


# --- search -----------------------------------------------------------------

_STOP = {"with", "and", "or", "the", "of", "in", "a", "an", "to", "for", "from", "as", "by", "on", "made", "type",
         "style", "includes", "including", "nfs", "ns", "not", "specified", "all", "types", "kind", "other", "than"}
_SYN = {"fresh": "raw", "cooked": "cooked", "wholemeal": "whole-wheat", "wholewheat": "whole-wheat",
        "yoghurt": "yogurt", "courgette": "zucchini", "aubergine": "eggplant", "prawns": "shrimp", "prawn": "shrimp",
        "crisps": "chips", "rocket": "arugula", "coriander": "cilantro", "beetroot": "beets", "mince": "ground",
        "minced": "ground", "skimmed": "skim", "porridge": "oatmeal", "chilli": "chili", "fibre": "fiber"}


def tokens(text: str) -> List[str]:
    out = []
    for t in re.findall(r"[a-z0-9%]+", str(text).lower()):
        if t in _STOP:
            continue
        t = _SYN.get(t, t)
        if len(t) > 3 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("oes"):
            t = t[:-2]
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class Index:
    """Tiny IDF-weighted token index over reference food names."""

    def __init__(self, foods: pd.DataFrame):
        self.foods = foods
        self.toks = [tokens(n) for n in foods["name"]]
        df: Dict[str, int] = {}
        for ts in self.toks:
            for t in set(ts):
                df[t] = df.get(t, 0) + 1
        n = len(self.toks)
        self.idf = {t: float(np.log(1 + n / c)) for t, c in df.items()}
        self.post: Dict[str, List[int]] = {}
        for i, ts in enumerate(self.toks):
            for t in set(ts):
                self.post.setdefault(t, []).append(i)
        self.norm = np.array([sum(self.idf[t] for t in set(ts)) or 1.0 for ts in self.toks])
        self.cls = foods["cls"].to_numpy() if "cls" in foods.columns else np.array(["other"] * len(foods))
        self._kcal = foods["Energy (kcal)"].to_numpy(dtype=float)
        self._max_idf = max(self.idf.values()) if self.idf else 1.0
        self._post_arr = {t: np.array(v) for t, v in self.post.items()}
        lead: Dict[str, List[int]] = {}
        for i, ts in enumerate(self.toks):
            if ts:
                lead.setdefault(ts[0], []).append(i)
        self._first_arr = {t: np.array(v) for t, v in lead.items()}

    def _scores(self, query: str, kcal_100g: Optional[float], wanted, strict: bool = False) -> Optional[np.ndarray]:
        """Similarity of every food to ``query`` (as in ``search``).  ``strict`` also counts
        query words this table has never seen, so a one-word overlap can't look like a match."""
        q = tokens(query)
        if not q:
            return None
        qw = {t: self.idf.get(t, self._max_idf if strict else 0.0) for t in set(q)}
        qnorm = sum(qw.values()) or 1.0
        score = np.zeros(len(self.toks))
        first = np.zeros(len(self.toks))
        for t, w in qw.items():
            hits = self._post_arr.get(t)
            if hits is not None:
                score[hits] += w
            lead = self._first_arr.get(t)
            if lead is not None:
                first[lead] = 1.0
        sim = score / np.sqrt(qnorm * self.norm)
        sim = sim * (1.0 + 0.15 * first)
        if kcal_100g is not None and kcal_100g > 0:
            rel = np.abs(self._kcal - kcal_100g) / np.maximum(kcal_100g, 20.0)
            sim = sim * np.exp(-1.5 * np.minimum(np.where(np.isnan(rel), 1.0, rel), 2.0))
        sim = np.where(self.cls == "baby", sim * 0.5, sim)
        if wanted:
            sim = sim * np.where(np.isin(self.cls, list(wanted)), 1.3, np.where(self.cls == "mixed", 0.9, 0.7))
        return sim

    def best(self, query: str, kcal_100g: Optional[float] = None, classes=None) -> Tuple[int, float]:
        """(row position, score) of the best match - the lean form of ``search`` for bulk use."""
        sim = self._scores(query, kcal_100g, classes)
        if sim is None:
            return -1, 0.0
        i = int(np.argmax(sim))
        return i, float(sim[i])

    def search(self, query: str, k: int = 10, kcal_100g: Optional[float] = None,
               sources: Optional[List[str]] = None, category: Optional[str] = None) -> pd.DataFrame:
        q = tokens(query)
        if not q:
            return self.foods.iloc[0:0]
        qw = {t: self.idf.get(t, 0.0) for t in set(q)}
        qnorm = sum(qw.values()) or 1.0
        score = np.zeros(len(self.toks))
        for t, w in qw.items():
            for i in self.post.get(t, ()):
                score[i] += w
        # symmetric overlap: reward covering the query, penalise extra words
        sim = score / np.sqrt(qnorm * self.norm)
        # earlier words in a food name matter most ("Milk, whole" vs "Chocolate, milk")
        first = np.array([1.0 if ts and ts[0] in qw else 0.0 for ts in self.toks])
        sim = sim * (1.0 + 0.15 * first)
        if kcal_100g is not None and kcal_100g > 0:
            ref_k = self.foods["Energy (kcal)"].to_numpy(dtype=float)
            rel = np.abs(ref_k - kcal_100g) / np.maximum(kcal_100g, 20.0)
            sim = sim * np.exp(-1.5 * np.minimum(rel, 2.0))
        sim = np.where(self.cls == "baby", sim * 0.5, sim)
        wanted = CATEGORY_CLASSES.get(category or "")
        if wanted:
            sim = sim * np.where(np.isin(self.cls, list(wanted)), 1.3, np.where(self.cls == "mixed", 0.9, 0.7))
        if sources:
            sim = np.where(self.foods["source"].isin(sources).to_numpy(), sim, 0.0)
        top = np.argsort(-sim)[:k]
        res = self.foods.iloc[top][["ref", "name", "Energy (kcal)", "Protein (g)", "Carbs (g)", "Fat (g)", "Fiber (g)"]].copy()
        res.insert(0, "score", sim[top].round(3))
        return res[res["score"] > 0]


if __name__ == "__main__":
    import sys

    foods, portions = load(rebuild="--rebuild" in sys.argv)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(foods.groupby("source").size())
        print("filled cells per column (share of foods):")
        print(foods.groupby("source")[NUTRIENTS].agg(lambda s: round(s.notna().mean(), 2)).T.to_string())
    else:
        pd.set_option("display.width", 220, "display.max_colwidth", 90)
        idx = Index(foods)
        for q in args:
            print(f"\n== {q}")
            print(idx.search(q, k=12).to_string(index=False))
