# Cronometer servings augmentation

Cronometer's current `servings.csv` export lists what was eaten but not what was in it, and its daily
totals under-count every nutrient that a food's record happens to lack (label-only branded foods,
custom meals such as DropChef). This folder rebuilds a full per-food nutrient table: the same 52 nutrient
columns as the 2025 detailed export, for every diary entry, with a note of where each row's numbers came
from and how far to trust them. It also adds two nutrients Cronometer's export never had: choline and iodine.

## Re-running after a new export

1. Save the new exports over the old ones in `cronometer_data/`:
   - `servings.csv` (Food & Recipe Entries) and `dailysummary.csv` (Daily Nutrition), full history.
2. Print the diary to PDF into `cronometer_data/recent_diary/` (More > Print Report > *Full diary*, any date
   ranges; several PDFs are fine, later files win on overlapping days).
   **Scroll to the bottom of the preview and wait until no day says "Loading..." before printing** - the page
   loads days lazily, and a day that hadn't loaded gives no per-food calories. Cronometer rate-limits
   (HTTP 429) if you ask for long ranges quickly; 6-8 week ranges with a pause work.
3. Run it (about five seconds):

   ```bash
   .venv/bin/python -I cronometer_data/augment/build.py
   ```

4. Read `output/report.md`. It lists the days still missing a PDF, the foods with the weakest matches,
   and how the totals reconcile with Cronometer's.

New foods are matched automatically, at a lower confidence grade. To improve one, add a line to
`data/curation.tsv` and run `curate.py` (see *Improving a match* below), then `build.py` again.

On a fresh machine the reference tables (15 MB, not in git) come from `./fetch_reference.sh`.

**What is not in git.** The repository is public, so only the scripts are tracked. The exports, the diary
PDFs, `output/`, and the data files built from the diary (`data/curation.tsv`, `data/food_map.csv`,
`data/labels.csv`, `data/recipes.yaml`, `data/aliases.csv`, `data/dropchef_pages.csv`) are git-ignored and exist only in this
working folder - back them up with the folder, not with git. Without them the scripts still run, but
every food falls back to an automatic match.
The scripts need only what the app already uses (pandas, numpy, PyYAML) plus poppler's `pdftotext`
(`brew install poppler`).

## What comes out (`output/`)

| file | what it is |
|---|---|
| `servings_augmented.csv` | One row per diary entry, **same rows and order as `servings.csv`**. The first 58 columns are exactly the old detailed-export layout (so code written for that file reads this one); then `grams`, `grade`, `source`, `match`, `kcal_source`, `cells_from_cronometer`, `cells_filled`, and last `Choline (mg)`, `Iodine (µg)`, `Choline from`, `Iodine from`. |
| `daily_augmented.csv` | Per-day totals of the above (choline and iodine included), plus the share of that day's calories at each grade - use it to drop or down-weight shaky days. |
| `daily_comparison.csv` | Long table: date, nutrient, Cronometer's daily total, augmented total, difference. |
| `food_resolution.csv` | One row per food: how it was resolved, its calories, any macro correction applied. Sorted by calories - the to-do list. |
| `report.md` | Coverage, reconciliation against Cronometer, a hold-out accuracy test, assumptions. |

A blank cell means "no information", not zero (Cronometer's own convention). Supplements keep their
blanks on purpose: a creatine scoop has no potassium to impute.

### Grades

| grade | meaning |
|---|---|
| **A** | Cronometer's own complete record (from the 2025 detailed export), copied or scaled. |
| **B** | Cronometer's or a label's own numbers, with blanks filled from a matched reference food; or one of your recipes rebuilt from ingredients. |
| **C** | A hand-matched (or near-exact automatic) reference food, scaled to the calories Cronometer shows for the entry, macros reconciled to Cronometer's meal/day totals. |
| **D** | A weaker automatic match, or an entry whose calories had to be estimated because its day isn't in a diary PDF. |
| **E** | Calories only, or nothing. |

Macros (energy, protein, carbs, fat) are reliable at every grade from A to C because they are tied back
to Cronometer's totals. For micronutrients, A is exact, the imputed part of B/C is typically within
10-25% per day (see the hold-out table in the report), and D is indicative only.

## How it works

Each stage only uses the next when the previous one has nothing.

1. **Cronometer's own data.** `inputs.py` pairs every row with the 2025 detailed export where it can
   (handling renamed foods), and reads per-entry calories and gram weights out of the diary PDFs
   (`pdf_diary.py`). A food seen in the old export is propagated to later entries by unit, by weight or
   by calories. Stale recipes are caught by comparing against today's calories.
2. **Recipes** (`data/recipes.yaml`): your shakes from their real ingredients; DropChef meals from the
   ingredients their page names, in typical meal-kit amounts scaled to the published macros.
3. **Labels** (`data/labels.csv`): supplements and a few staples, typed in from the pack or solved from
   Cronometer's totals.
4. **Reference foods** (`data/food_map.csv`, built from `data/curation.tsv`): the nearest food in the
   USDA (SR Legacy, FNDDS, Foundation) and UK (McCance & Widdowson) tables, unified in `refdb.py`.
   The reference is scaled to the entry's *calories*, kept within 0.4-2.5x of its real weight so a bad
   match can't run away. Foods nobody has curated get an automatic match that respects Cronometer's
   category and the entry's calorie density.
5. **Blank filling.** Where Cronometer or a label supplies only part of a food (typically the label
   panel), the blanks come from the reference food; fatty-acid classes are scaled to the label's fat,
   amino acids to its protein, sugars/starch to its carbohydrate.
6. **Reconciliation.** Days without PDF calories are scaled so the day adds up to Cronometer's total.
   Then macros: where a printed meal contains exactly one food with unknown macros, the meal total
   gives them exactly ("clean meals", solved repeatedly); the rest get a per-food multiplier fitted so
   meals and days add up, staying as close to 1 as the totals allow.

## Choline and iodine

Neither was ever a column in Cronometer's export, so nothing here comes from Cronometer and the A-E grade
says nothing about them. They sit after the old layout and never affect the 52 columns.

- **Where the values come from.** Choline is measured in the USDA tables and iodine in the UK one; no
  table has both. When the reference tables are built (`refdb.py`), every reference food that lacks one
  borrows it from its closest analogue in the other table: the same kind of food, a similar name (the
  leading word counts most: "Haddock, ...") and a similar calorie density, corrected for water content.
  With no convincing analogue it gets the median of its food class. USDA mixed dishes get iodine summed
  over their ingredient lists instead.
- **How a diary row gets them.** From `data/labels.csv` where a label states them (the multivitamin's
  iodine), otherwise from the row's reference match or recipe ingredients, for the same amount of the
  reference food that the row's other nutrients were scaled to. Rows whose numbers are all Cronometer's
  own (grade A) had never needed a reference match before; they now use one for these two columns only.
- **`Choline from` / `Iodine from`** say how solid each value is, best first: `label`, `measured` (in the
  reference table itself), `ingredients`, `recipe`, `analogue` (borrowed), `typical` (class median).
  `output/report.md` shows how much of each total rests on which, and a test of how good a borrowed value is.
- **Correcting one.** A wrong value for a reference food goes in `data/reference_extras.tsv` (one line:
  reference id, nutrient, value per 100 g or another reference id); the reference cache rebuilds itself.
  A wrong *match* for a diary food goes in `data/curation.tsv` as before. Writing `nan` as the value
  leaves a food blank on purpose (whey protein powders: no data).
- **Read the totals as rough.** Iodine in milk moves with season and farm practice, and fish differs
  several-fold by species, so the daily iodine figure is good to perhaps 30%. Salt is treated as not
  iodised. After adding new foods, check the largest contributors in the report: a namesake match
  ("Easter Egg Pots" matched to eggs) shows up there first.

`diagnose.py` is the investigation tool behind several label values: it uses Cronometer's daily totals to
back out what Cronometer has stored for a food eaten often enough.

```bash
.venv/bin/python -I cronometer_data/augment/diagnose.py                 # where do we still fall short of Cronometer?
.venv/bin/python -I cronometer_data/augment/diagnose.py "Weetabix"      # what does Cronometer hold for this food?
```

## Improving a match

`data/curation.tsv` is the human-readable record of every judgement call, one line per food
(tab-separated): food name exactly as exported, then a *spec*.

```
Weetabix	wheat biscuits weetabix type fortified @cofid | sr:169040
Thindi Samosa Chaat	0.5*fndds:58124500 + 0.35*chickpeas from canned fat added @fndds + 0.15*yogurt plain whole milk @sr
```

- A spec is a search phrase (optionally limited to sources with `@sr`, `@fndds`, `@cofid`, `@ff`) or an
  explicit id. ` | ` adds fallbacks that only fill nutrients the first one lacks (the UK table has no
  caffeine or amino acids; FNDDS no manganese). `0.6*a + 0.4*b` mixes foods by weight.
- Optional further columns: confidence, what Cronometer itself holds (`all` / `label` / `macros`), a
  note, and gram weights for units the PDFs don't cover (`each=4; slice=40`).

```bash
.venv/bin/python -I cronometer_data/augment/curate.py --find "potato waffles" "kefir @sr,fndds"   # look for candidates
.venv/bin/python -I cronometer_data/augment/curate.py --dry-run     # show what every line resolves to
.venv/bin/python -I cronometer_data/augment/curate.py               # write data/food_map.csv
```

`curate.py` flags lines whose match has a calorie density far from what the diary shows.

If you log something under a stand-in name (one juice entry standing for whatever juice it was), add a line
to `data/aliases.csv` - `food,from,to,treat_as,note` - and those entries are resolved as `treat_as` for
that date range instead of inheriting the stand-in's own record. Give `treat_as` a line in `curation.tsv`.
For a supplement or a product whose label you have, add rows to `data/labels.csv` instead (values per
one logged unit). For something you cook, add it to `data/recipes.yaml`.

## Files

```
build.py          the pipeline (run this)
inputs.py         reads the exports and PDFs; quantity, unit, grams and calories per row
pdf_diary.py      diary-PDF parser
refdb.py          the four reference datasets, unified to Cronometer's columns; search index
curate.py         search phrases -> reference ids
diagnose.py       back-solve per-food values from Cronometer's daily totals
report.py         writes output/report.md
fetch_reference.sh  re-download the reference datasets
data/curation.tsv   hand matches (edit this)       data/food_map.csv  resolved matches (generated + supplements)
data/labels.csv     label values                   data/recipes.yaml  recipes
data/dropchef_pages.csv  what DropChef publishes for each logged dish
data/reference_extras.tsv  hand corrections to reference foods' choline and iodine
data/reference/     raw downloads + cache (git-ignored)
```

## Known limits

- **Added sugars** are only present where Cronometer supplied them; none of the public tables carry them.
  **Starch** likewise is sparse.
- Scaling a reference food by calories assumes the real product has a similar make-up. A much leaner or
  fattier product shifts all its nutrients proportionally; the macro reconciliation corrects protein, carbs
  and fat but not, say, the potassium that went with them.
- Fortification differs by country. UK/Irish cereals and milks are matched to UK table entries or labels
  where it matters (Weetabix, Cheerios, Super Milk); a US analogue of an Irish product may carry
  fortification the real one lacks.
- Days without a diary PDF have less certain per-entry calories. The day total is still right.
- The oxalate, phytate, soluble/insoluble fibre and individual fatty-acid columns of the daily summary are
  not rebuilt per food (the old servings export never had them).
- **Choline and iodine** have no Cronometer total to check against, and whey protein isolate has no value
  for either (see *Choline and iodine*).
