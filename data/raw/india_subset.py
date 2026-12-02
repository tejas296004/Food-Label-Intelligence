# 02b_india_subset.py
# Capstone 2: extract Indian products from Open Food Facts as a HOLD-OUT TEST SET.
#
# Why: the main sample is mostly US products (only ~1% Indian). A separate India set lets
# you report "performance on Indian products", which supports the real-world claim.
# Design: these products are removed from the training sample (done automatically by
# 02_cleaning.py) so there is no train/test leakage.
#
# Run order:  02b_india_subset.py  ->  02_cleaning.py (main)  ->  02_cleaning.py (India)
# Input : data/raw/food.parquet
# Output: data/processed/off_india_raw.parquet
#
# Source: Open Food Facts contributors, ODbL. https://world.openfoodfacts.org

# %% 0. Setup
import os
import duckdb

os.makedirs("data/processed", exist_ok=True)
PARQUET = "data/raw/food.parquet"
con = duckdb.connect()
con.sql("SET memory_limit='4GB'")
con.sql("SET temp_directory='data/processed/duckdb_tmp'")

# %% 1. Same columns as 01_data_collection.py, filtered to India
NUTRIENTS = {
    "energy_kcal_100g": "energy-kcal",
    "fat_100g": "fat",
    "saturated_fat_100g": "saturated-fat",
    "sugars_100g": "sugars",
    "salt_100g": "salt",
    "fiber_100g": "fiber",
    "proteins_100g": "proteins",
    "carbohydrates_100g": "carbohydrates",
}
nutr_cols = ",\n    ".join(
    f"list_filter(nutriments, x -> x.name = '{name}')[1].\"100g\" AS {col}"
    for col, name in NUTRIENTS.items()
)

MAX_ROWS = 100_000   # safety cap; India has far fewer products than this
query = f"""
SELECT
    code,
    list_filter(product_name, x -> x.lang = 'en')[1].text      AS product_name,
    list_filter(ingredients_text, x -> x.lang = 'en')[1].text  AS ingredients_text,
    allergens_tags, traces_tags, ingredients_analysis_tags,
    additives_tags, categories_tags, countries_tags,
    nova_group, nutriscore_grade,
    {nutr_cols}
FROM '{PARQUET}'
WHERE list_contains(countries_tags, 'en:india')
  AND len(list_filter(ingredients_text, x -> x.lang = 'en')) > 0
  AND length(list_filter(ingredients_text, x -> x.lang = 'en')[1].text) > 10
ORDER BY hash(code)
LIMIT {MAX_ROWS}
"""
con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
india = con.sql(query).df()
print("Indian products with English ingredient text:", india.shape)

# %% 2. Quick look
print(india.isna().mean().sort_values(ascending=False).round(3).head(10))
print("\nNOVA:\n", india["nova_group"].value_counts(dropna=False))
print("\nNutri-Score:\n", india["nutriscore_grade"].value_counts(dropna=False))
print("\nTop allergen tags:\n", india["allergens_tags"].explode().value_counts().head(15))

# %% 3. Save
india.to_parquet("data/processed/off_india_raw.parquet", index=False)
print("Saved data/processed/off_india_raw.parquet")