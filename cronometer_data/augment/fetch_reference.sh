#!/bin/bash
# Download the four public food-composition datasets refdb.py reads (about 15 MB).
# Only needed on a fresh machine: the files are kept out of git (see data/reference/.gitignore).
set -euo pipefail
cd "$(dirname "$0")/data/reference"
fetch() {  # fetch <subdir> <filename> <url>
  mkdir -p "$1"
  if [ -s "$1/$2" ]; then echo "have $1/$2"; return; fi
  echo "downloading $1/$2"
  curl -fsS -m 600 -A "curl" -o "$1/$2" "$3"
}
fetch usda_sr_legacy  FoodData_Central_sr_legacy_food_csv_2018-04.zip \
  "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip"
fetch usda_fndds      FoodData_Central_survey_food_csv_2024-10-31.zip \
  "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_csv_2024-10-31.zip"
fetch usda_foundation FoodData_Central_foundation_food_json_2025-04-24.zip \
  "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_foundation_food_json_2025-04-24.zip"
fetch cofid           McCance_Widdowsons_Composition_of_Foods_Integrated_Dataset_2021.xlsx \
  "https://assets.publishing.service.gov.uk/government/uploads/system/uploads/attachment_data/file/971018/McCance_Widdowsons_Composition_of_Foods_Integrated_Dataset_2021..xlsx"
rm -rf _cache
echo "done - the next build.py run rebuilds the merged table"
