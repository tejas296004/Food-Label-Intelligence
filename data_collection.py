# 01_data_collection.py
# Capstone 2: AI-Based Packaged Food Intelligence System
# Day 1: download Open Food Facts, inspect the schema, extract a working sample.
#
# Works in Colab, Jupyter or VS Code (each "# %%" block is a cell).
# Source: Open Food Facts contributors, ODbL. https://world.openfoodfacts.org
# Record your download date for the citation in the report.

# %% 0. Setup (run once)
# !pip install duckdb pandas pyarrow
import os, datetime
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
print("Download date (for citation):", datetime.date.today())

# %% 1. Download the Parquet file once (large, a few GB; needs good internet)
# Colab / Linux / Mac:
# !wget -O data/raw/food.parquet "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet?download=true"
# Windows (PowerShell): use Invoke-WebRequest with the same URL, or download in the browser.
PARQUET = "data/raw/food.parquet"

# %% 2. Inspect the real schema FIRST (column names and types)
import duckdb
con = duckdb.connect()
# Low-RAM safety (laptop): cap memory and let DuckDB spill to disk. Lower if needed.
con.sql("SET memory_limit='4GB'")
con.sql("SET temp_directory='data/processed/duckdb_tmp'")
schema = con.sql(f"DESCRIBE SELECT * FROM '{PARQUET}'").df()
print(schema[["column_name", "column_type"]].to_string())
# Look for: ingredients_text, allergens_tags, traces_tags, ingredients_analysis_tags,
# additives_tags, categories_tags, countries_tags, nova_group, nutriscore_grade, nutriments.
# If a name differs, adjust the query below. If you get stuck, paste this output to Claude.

# %% 3. Peek at how nested columns look
print(con.sql(f"""
    SELECT ingredients_text, nutriments
    FROM '{PARQUET}'
    WHERE ingredients_text IS NOT NULL
    LIMIT 2
""").df().iloc[0].to_dict())

# %% 4. Extract a working sample (English ingredients, deterministic pseudo-random sample)
# Assumes the nested-list schema: ingredients_text = list of {lang, text},
# nutriments = list of {name, value, 100g, ...}. Adjust after step 2/3 if yours differs.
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

SAMPLE_SIZE = 150_000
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
WHERE len(list_filter(ingredients_text, x -> x.lang = 'en')) > 0
  AND length(list_filter(ingredients_text, x -> x.lang = 'en')[1].text) > 10
ORDER BY hash(code)
LIMIT {SAMPLE_SIZE}
"""
con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
df = con.sql(query).df()
print(df.shape)

# %% 5. First look: missing values and target availability
print(df.isna().mean().sort_values(ascending=False).round(3))
print("\nNOVA counts:\n", df["nova_group"].value_counts(dropna=False))
print("\nNutri-Score counts:\n", df["nutriscore_grade"].value_counts(dropna=False))
print("\nTop allergen tags:")
print(df["allergens_tags"].explode().value_counts().head(25))

# %% 6. Save the raw sample (cleaning happens in notebook 02)
df.to_parquet("data/processed/off_sample_raw.parquet", index=False)
print("Saved data/processed/off_sample_raw.parquet")