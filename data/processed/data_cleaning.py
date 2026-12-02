# 02_cleaning.py
# Capstone 2: AI-Based Packaged Food Intelligence System
# Day 2: clean the Open Food Facts sample, build the 14 allergen labels,
# validate nutrition values, and write a cleaning log (for your report).
#
# Input : data/processed/off_sample_raw.parquet   (from 01_data_collection.py)
# Output: data/processed/off_clean.parquet        (master cleaned table)
#         reports/off_clean_log.csv               (rows kept after each step)
#
# Source: Open Food Facts contributors, ODbL. https://world.openfoodfacts.org

# %% 0. Imports and setup
import os, re, html
import numpy as np
import pandas as pd

os.makedirs("data/processed", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Main run: leave as is. For the India hold-out set, change to
# INPUT_NAME = "off_india_raw" and OUTPUT_NAME = "off_india_clean", then run again.
INPUT_NAME = "off_india_raw"
OUTPUT_NAME = "off_india_clean"

RAW = f"data/processed/{INPUT_NAME}.parquet"
df = pd.read_parquet(RAW)
log = [("0. raw sample", len(df))]

def snap(step):
    log.append((step, len(df)))
    print(f"{step:<55} rows left: {len(df):>7}")

print("Loaded", df.shape)

# %% 1. Drop rows where allergen information is unknown (null, not empty)
# null = nobody recorded allergens; an empty list = recorded as "no allergens".
df = df[df["allergens_tags"].notna()].copy()
snap("1. allergens_tags known")

# Indian products (if extracted by 02b_india_subset.py) are kept OUT of the training
# sample so they can serve as a clean hold-out test set (no train/test leakage).
INDIA_RAW = "data/processed/off_india_raw.parquet"
if INPUT_NAME == "off_sample_raw" and os.path.exists(INDIA_RAW):
    india_codes = set(pd.read_parquet(INDIA_RAW, columns=["code"])["code"])
    df = df[~df["code"].isin(india_codes)].copy()
    snap("1b. Indian products moved to hold-out test set")

# %% 2. Data-quality finding: OFF wraps allergens in HTML spans (leakage risk!)
# Example seen: <span class="allergen">milk</span>. If these tags stay in the text,
# a model can "cheat" by learning the tag. We strip them in the next step.
df["had_html_markup"] = df["ingredients_text"].str.contains("<span", regex=False)
print(f"Texts with HTML allergen markup: {df['had_html_markup'].mean():.1%}")

# %% 3. Text cleaning: strip HTML, split off allergen statements, normalize
TAG_RE = re.compile(r"<[^>]+>")
PCT_RE = re.compile(r"\d+(?:[.,]\d+)?\s*%")
LEADING_RE = re.compile(r"^\s*ingredients?\s*[:\-]?\s*", re.I)
LESS_OF_RE = re.compile(
    r"\bcontains?\s*(?:less\s+than\s*)?\d+(?:[.,]\d+)?\s*%\s*(?:or\s+less\s*)?(?:of\s*)?:?"
    r"|\bcontains?\s+one\s+or\s+more\s+of\s+the\s+following\s*:?", re.I)
# Statement markers ("may contain ...", "contains: milk"). The lookahead avoids
# cutting US lists like "contains 2% or less of: salt, ...".
STATEMENT_RE = re.compile(
    r"\b(?:may\s+contain|can\s+contain|contains?\b(?!\s*:?\s*(?:\d|less\b|one\s+or\s+more))"
    r"|traces?\s+of|allergy\s+advice|allergen\s+(?:advice|information)|for\s+allergens?)",
    re.I,
)
EN_WORDS = {
    "water", "sugar", "salt", "oil", "flour", "milk", "and", "with", "of", "starch",
    "cocoa", "butter", "egg", "eggs", "rice", "corn", "wheat", "natural", "flavour",
    "flavouring", "flavor", "acid", "powder", "extract", "vegetable", "syrup",
    "spices", "yeast", "contains", "may",
}

def strip_markup(t):
    t = TAG_RE.sub(" ", t)
    t = html.unescape(t)
    t = t.replace("_", " ")            # OFF sometimes marks allergens as _milk_
    return re.sub(r"[\r\n]+", " ", t)

def split_statement(t):
    m = STATEMENT_RE.search(t)
    if m and m.start() >= 15:          # keep at least some ingredient text
        return t[: m.start()], t[m.start():]
    return t, ""

def normalize(t):
    t = t.lower()
    t = LEADING_RE.sub("", t)
    t = LESS_OF_RE.sub(" ", t)               # "contains 2% or less of:" / "contains one or more of the following:"
    t = PCT_RE.sub(" ", t)
    t = re.sub(r"[()\[\]{}:;./\\|*]", ",", t)   # keep sub-ingredients, drop brackets
    t = re.sub(r"[^a-z0-9, \-]", " ", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"(\s*,\s*)+", ", ", t)
    return t.strip(" ,")

# Words that are common in French/German/Spanish/Italian/Dutch/Portuguese ingredient
# lists but not in English ones. Used to REJECT clearly non-English text.
NON_EN_WORDS = {
    "de", "du", "des", "et", "le", "la", "les", "sucre", "sel", "farine", "lait", "eau",
    "huile", "avec", "sans", "poudre", "und", "mit", "zucker", "salz", "wasser", "mehl",
    "milch", "ohne", "weizen", "con", "azucar", "sal", "agua", "harina", "leche", "aceite",
    "sin", "zucchero", "sale", "acqua", "farina", "latte", "olio", "senza", "suiker", "zout",
    "melk", "bloem", "farinha", "leite", "acucar",
}

def english_check(t):
    """Return 'ok' or the reason the text is rejected.
    Short English lists such as 'almonds' or 'basmati rice' are kept."""
    if not t:
        return "empty"
    if sum(c.isascii() for c in t) / len(t) < 0.95:
        return "non_ascii"
    toks = set(re.findall(r"[a-z]+", t.lower()))
    foreign = toks & NON_EN_WORDS
    if len(foreign) >= 2 or (len(foreign) == 1 and not (toks & EN_WORDS)):
        return "non_english_words"
    return "ok"

stripped = df["ingredients_text"].apply(strip_markup)
reason = stripped.apply(english_check)
print("English check, rows by outcome:\n", reason.value_counts().to_string())
for r_name, r_count in reason.value_counts().items():
    if r_name != "ok":
        log.append((f"3a. dropped ({r_name})", int(r_count)))
df = df[reason == "ok"].copy()
stripped = stripped.loc[df.index]
snap("3a. English ingredient text kept")

parts = stripped.apply(split_statement)
df["ingredients_clean"] = parts.apply(lambda p: normalize(p[0]))
df["declared_statement"] = parts.apply(lambda p: normalize(p[1]))
df["had_statement"] = df["declared_statement"].str.len() > 0
print(f"Texts with a Contains / May-contain statement: {df['had_statement'].mean():.1%}")

df = df[df["ingredients_clean"].str.len() >= 5].copy()
snap("3b. ingredient text not empty after cleaning")

df = df.drop_duplicates(subset="ingredients_clean").copy()
snap("3c. duplicate ingredient texts removed")
df["n_ingredients"] = df["ingredients_clean"].str.count(",") + 1

# %% 4. The 14 allergen labels (from OFF allergens_tags) + "may contain" labels
ALLERGEN_TAGS = {
    "gluten": "en:gluten",
    "crustaceans": "en:crustaceans",
    "eggs": "en:eggs",
    "fish": "en:fish",
    "peanuts": "en:peanuts",
    "soy": "en:soybeans",
    "milk": "en:milk",
    "tree_nuts": "en:nuts",
    "celery": "en:celery",
    "mustard": "en:mustard",
    "sesame": "en:sesame-seeds",
    "sulphites": "en:sulphur-dioxide-and-sulphites",
    "lupin": "en:lupin",
    "molluscs": "en:molluscs",
}
allergen_sets = df["allergens_tags"].apply(lambda a: set(a))
trace_sets = df["traces_tags"].apply(lambda a: set(a) if a is not None else set())
for name, tag in ALLERGEN_TAGS.items():
    df[f"allergen_{name}"] = allergen_sets.apply(lambda s: int(tag in s)).astype("int8")
    df[f"trace_{name}"] = trace_sets.apply(lambda s: int(tag in s)).astype("int8")

ALLERGEN_COLS = [f"allergen_{n}" for n in ALLERGEN_TAGS]
df["n_allergens"] = df[ALLERGEN_COLS].sum(axis=1)

# %% 5. Optional diet labels (bonus; not promised in the proposal)
def tri(tags, pos, neg):
    s = set(tags) if tags is not None else set()
    return 1.0 if pos in s else 0.0 if neg in s else np.nan

df["diet_vegan"] = df["ingredients_analysis_tags"].apply(lambda t: tri(t, "en:vegan", "en:non-vegan"))
df["diet_vegetarian"] = df["ingredients_analysis_tags"].apply(lambda t: tri(t, "en:vegetarian", "en:non-vegetarian"))
df["diet_palm_oil"] = df["ingredients_analysis_tags"].apply(lambda t: tri(t, "en:palm-oil", "en:palm-oil-free"))

# %% 6. Target availability and nutrition validation
NUTR = ["energy_kcal_100g", "fat_100g", "saturated_fat_100g", "sugars_100g",
        "salt_100g", "fiber_100g", "proteins_100g", "carbohydrates_100g"]
n = df[NUTR]
grams = NUTR[1:]
nutrition_valid = (
    n.notna().all(axis=1)
    & (n[grams].ge(0) & n[grams].le(100)).all(axis=1)
    & n["energy_kcal_100g"].between(0, 950)
    & (n["saturated_fat_100g"] <= n["fat_100g"] + 0.5)
    & (n["sugars_100g"] <= n["carbohydrates_100g"] + 0.5)
    & ((n["fat_100g"] + n["carbohydrates_100g"] + n["proteins_100g"]) <= 105)
)
df["nova_ok"] = df["nova_group"].notna()
df["grade_ok"] = nutrition_valid & df["nutriscore_grade"].isin(list("abcde"))
df["is_india"] = df["countries_tags"].apply(lambda t: t is not None and "en:india" in set(t))

log.append(("4. rows usable for NOVA model", int(df["nova_ok"].sum())))
log.append(("5. rows usable for nutrition grade model", int(df["grade_ok"].sum())))
log.append(("6. Indian products in clean set", int(df["is_india"].sum())))
print("Usable for NOVA :", int(df["nova_ok"].sum()))
print("Usable for grade:", int(df["grade_ok"].sum()))
print("Indian products :", int(df["is_india"].sum()))

# %% 7. Quick summaries for your EDA notes
print("\nAllergen prevalence (positives per label):")
print(df[ALLERGEN_COLS].sum().sort_values(ascending=False).to_string())
print("\nNOVA distribution (usable rows):")
print(df.loc[df["nova_ok"], "nova_group"].value_counts().sort_index().to_string())
print("\nNutri-Score distribution (usable rows):")
print(df.loc[df["grade_ok"], "nutriscore_grade"].value_counts().sort_index().to_string())
print("\nExample cleaned rows:")
print(df[["ingredients_clean", "declared_statement"]].head(3).to_string())

# %% 8. Save the cleaned table and the cleaning log
KEEP = (
    ["code", "product_name", "ingredients_clean", "declared_statement", "had_statement",
     "had_html_markup", "n_ingredients", "n_allergens", "countries_tags", "is_india",
     "categories_tags", "additives_tags", "nova_group", "nutriscore_grade"]
    + NUTR + ALLERGEN_COLS + [f"trace_{n}" for n in ALLERGEN_TAGS]
    + ["diet_vegan", "diet_vegetarian", "diet_palm_oil", "nova_ok", "grade_ok"]
)
df[KEEP].to_parquet(f"data/processed/{OUTPUT_NAME}.parquet", index=False)
pd.DataFrame(log, columns=["step", "rows"]).to_csv(f"reports/{OUTPUT_NAME}_log.csv", index=False)
print(f"\nSaved data/processed/{OUTPUT_NAME}.parquet and reports/{OUTPUT_NAME}_log.csv")# 02_cleaning.py
# Capstone 2: AI-Based Packaged Food Intelligence System
# Day 2: clean the Open Food Facts sample, build the 14 allergen labels,
# validate nutrition values, and write a cleaning log (for your report).
#
# Input : data/processed/off_sample_raw.parquet   (from 01_data_collection.py)
# Output: data/processed/off_clean.parquet        (master cleaned table)
#         reports/off_clean_log.csv               (rows kept after each step)
#
# Source: Open Food Facts contributors, ODbL. https://world.openfoodfacts.org

# %% 0. Imports and setup
import os, re, html
import numpy as np
import pandas as pd

os.makedirs("data/processed", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Main run: leave as is. For the India hold-out set, change to
# INPUT_NAME = "off_india_raw" and OUTPUT_NAME = "off_india_clean", then run again.
INPUT_NAME = "off_sample_raw"
OUTPUT_NAME = "off_clean"

RAW = f"data/processed/{INPUT_NAME}.parquet"
df = pd.read_parquet(RAW)
log = [("0. raw sample", len(df))]

def snap(step):
    log.append((step, len(df)))
    print(f"{step:<55} rows left: {len(df):>7}")

print("Loaded", df.shape)

# %% 1. Drop rows where allergen information is unknown (null, not empty)
# null = nobody recorded allergens; an empty list = recorded as "no allergens".
df = df[df["allergens_tags"].notna()].copy()
snap("1. allergens_tags known")

# Indian products (if extracted by 02b_india_subset.py) are kept OUT of the training
# sample so they can serve as a clean hold-out test set (no train/test leakage).
INDIA_RAW = "data/processed/off_india_raw.parquet"
if INPUT_NAME == "off_sample_raw" and os.path.exists(INDIA_RAW):
    india_codes = set(pd.read_parquet(INDIA_RAW, columns=["code"])["code"])
    df = df[~df["code"].isin(india_codes)].copy()
    snap("1b. Indian products moved to hold-out test set")

# %% 2. Data-quality finding: OFF wraps allergens in HTML spans (leakage risk!)
# Example seen: <span class="allergen">milk</span>. If these tags stay in the text,
# a model can "cheat" by learning the tag. We strip them in the next step.
df["had_html_markup"] = df["ingredients_text"].str.contains("<span", regex=False)
print(f"Texts with HTML allergen markup: {df['had_html_markup'].mean():.1%}")

# %% 3. Text cleaning: strip HTML, split off allergen statements, normalize
TAG_RE = re.compile(r"<[^>]+>")
PCT_RE = re.compile(r"\d+(?:[.,]\d+)?\s*%")
LEADING_RE = re.compile(r"^\s*ingredients?\s*[:\-]?\s*", re.I)
LESS_OF_RE = re.compile(
    r"\bcontains?\s*(?:less\s+than\s*)?\d+(?:[.,]\d+)?\s*%\s*(?:or\s+less\s*)?(?:of\s*)?:?"
    r"|\bcontains?\s+one\s+or\s+more\s+of\s+the\s+following\s*:?", re.I)
# Statement markers ("may contain ...", "contains: milk"). The lookahead avoids
# cutting US lists like "contains 2% or less of: salt, ...".
STATEMENT_RE = re.compile(
    r"\b(?:may\s+contain|can\s+contain|contains?\b(?!\s*:?\s*(?:\d|less\b|one\s+or\s+more))"
    r"|traces?\s+of|allergy\s+advice|allergen\s+(?:advice|information)|for\s+allergens?)",
    re.I,
)
EN_WORDS = {
    "water", "sugar", "salt", "oil", "flour", "milk", "and", "with", "of", "starch",
    "cocoa", "butter", "egg", "eggs", "rice", "corn", "wheat", "natural", "flavour",
    "flavouring", "flavor", "acid", "powder", "extract", "vegetable", "syrup",
    "spices", "yeast", "contains", "may",
}

def strip_markup(t):
    t = TAG_RE.sub(" ", t)
    t = html.unescape(t)
    t = t.replace("_", " ")            # OFF sometimes marks allergens as _milk_
    return re.sub(r"[\r\n]+", " ", t)

def split_statement(t):
    m = STATEMENT_RE.search(t)
    if m and m.start() >= 15:          # keep at least some ingredient text
        return t[: m.start()], t[m.start():]
    return t, ""

def normalize(t):
    t = t.lower()
    t = LEADING_RE.sub("", t)
    t = LESS_OF_RE.sub(" ", t)               # "contains 2% or less of:" / "contains one or more of the following:"
    t = PCT_RE.sub(" ", t)
    t = re.sub(r"[()\[\]{}:;./\\|*]", ",", t)   # keep sub-ingredients, drop brackets
    t = re.sub(r"[^a-z0-9, \-]", " ", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"(\s*,\s*)+", ", ", t)
    return t.strip(" ,")

# Words that are common in French/German/Spanish/Italian/Dutch/Portuguese ingredient
# lists but not in English ones. Used to REJECT clearly non-English text.
NON_EN_WORDS = {
    "de", "du", "des", "et", "le", "la", "les", "sucre", "sel", "farine", "lait", "eau",
    "huile", "avec", "sans", "poudre", "und", "mit", "zucker", "salz", "wasser", "mehl",
    "milch", "ohne", "weizen", "con", "azucar", "sal", "agua", "harina", "leche", "aceite",
    "sin", "zucchero", "sale", "acqua", "farina", "latte", "olio", "senza", "suiker", "zout",
    "melk", "bloem", "farinha", "leite", "acucar",
}

def english_check(t):
    """Return 'ok' or the reason the text is rejected.
    Short English lists such as 'almonds' or 'basmati rice' are kept."""
    if not t:
        return "empty"
    if sum(c.isascii() for c in t) / len(t) < 0.95:
        return "non_ascii"
    toks = set(re.findall(r"[a-z]+", t.lower()))
    foreign = toks & NON_EN_WORDS
    if len(foreign) >= 2 or (len(foreign) == 1 and not (toks & EN_WORDS)):
        return "non_english_words"
    return "ok"

stripped = df["ingredients_text"].apply(strip_markup)
reason = stripped.apply(english_check)
print("English check, rows by outcome:\n", reason.value_counts().to_string())
for r_name, r_count in reason.value_counts().items():
    if r_name != "ok":
        log.append((f"3a. dropped ({r_name})", int(r_count)))
df = df[reason == "ok"].copy()
stripped = stripped.loc[df.index]
snap("3a. English ingredient text kept")

parts = stripped.apply(split_statement)
df["ingredients_clean"] = parts.apply(lambda p: normalize(p[0]))
df["declared_statement"] = parts.apply(lambda p: normalize(p[1]))
df["had_statement"] = df["declared_statement"].str.len() > 0
print(f"Texts with a Contains / May-contain statement: {df['had_statement'].mean():.1%}")

df = df[df["ingredients_clean"].str.len() >= 5].copy()
snap("3b. ingredient text not empty after cleaning")

df = df.drop_duplicates(subset="ingredients_clean").copy()
snap("3c. duplicate ingredient texts removed")
df["n_ingredients"] = df["ingredients_clean"].str.count(",") + 1

# %% 4. The 14 allergen labels (from OFF allergens_tags) + "may contain" labels
ALLERGEN_TAGS = {
    "gluten": "en:gluten",
    "crustaceans": "en:crustaceans",
    "eggs": "en:eggs",
    "fish": "en:fish",
    "peanuts": "en:peanuts",
    "soy": "en:soybeans",
    "milk": "en:milk",
    "tree_nuts": "en:nuts",
    "celery": "en:celery",
    "mustard": "en:mustard",
    "sesame": "en:sesame-seeds",
    "sulphites": "en:sulphur-dioxide-and-sulphites",
    "lupin": "en:lupin",
    "molluscs": "en:molluscs",
}
allergen_sets = df["allergens_tags"].apply(lambda a: set(a))
trace_sets = df["traces_tags"].apply(lambda a: set(a) if a is not None else set())
for name, tag in ALLERGEN_TAGS.items():
    df[f"allergen_{name}"] = allergen_sets.apply(lambda s: int(tag in s)).astype("int8")
    df[f"trace_{name}"] = trace_sets.apply(lambda s: int(tag in s)).astype("int8")

ALLERGEN_COLS = [f"allergen_{n}" for n in ALLERGEN_TAGS]
df["n_allergens"] = df[ALLERGEN_COLS].sum(axis=1)

# %% 5. Optional diet labels (bonus; not promised in the proposal)
def tri(tags, pos, neg):
    s = set(tags) if tags is not None else set()
    return 1.0 if pos in s else 0.0 if neg in s else np.nan

df["diet_vegan"] = df["ingredients_analysis_tags"].apply(lambda t: tri(t, "en:vegan", "en:non-vegan"))
df["diet_vegetarian"] = df["ingredients_analysis_tags"].apply(lambda t: tri(t, "en:vegetarian", "en:non-vegetarian"))
df["diet_palm_oil"] = df["ingredients_analysis_tags"].apply(lambda t: tri(t, "en:palm-oil", "en:palm-oil-free"))

# %% 6. Target availability and nutrition validation
NUTR = ["energy_kcal_100g", "fat_100g", "saturated_fat_100g", "sugars_100g",
        "salt_100g", "fiber_100g", "proteins_100g", "carbohydrates_100g"]
n = df[NUTR]
grams = NUTR[1:]
nutrition_valid = (
    n.notna().all(axis=1)
    & (n[grams].ge(0) & n[grams].le(100)).all(axis=1)
    & n["energy_kcal_100g"].between(0, 950)
    & (n["saturated_fat_100g"] <= n["fat_100g"] + 0.5)
    & (n["sugars_100g"] <= n["carbohydrates_100g"] + 0.5)
    & ((n["fat_100g"] + n["carbohydrates_100g"] + n["proteins_100g"]) <= 105)
)
df["nova_ok"] = df["nova_group"].notna()
df["grade_ok"] = nutrition_valid & df["nutriscore_grade"].isin(list("abcde"))
df["is_india"] = df["countries_tags"].apply(lambda t: t is not None and "en:india" in set(t))

log.append(("4. rows usable for NOVA model", int(df["nova_ok"].sum())))
log.append(("5. rows usable for nutrition grade model", int(df["grade_ok"].sum())))
log.append(("6. Indian products in clean set", int(df["is_india"].sum())))
print("Usable for NOVA :", int(df["nova_ok"].sum()))
print("Usable for grade:", int(df["grade_ok"].sum()))
print("Indian products :", int(df["is_india"].sum()))

# %% 7. Quick summaries for your EDA notes
print("\nAllergen prevalence (positives per label):")
print(df[ALLERGEN_COLS].sum().sort_values(ascending=False).to_string())
print("\nNOVA distribution (usable rows):")
print(df.loc[df["nova_ok"], "nova_group"].value_counts().sort_index().to_string())
print("\nNutri-Score distribution (usable rows):")
print(df.loc[df["grade_ok"], "nutriscore_grade"].value_counts().sort_index().to_string())
print("\nExample cleaned rows:")
print(df[["ingredients_clean", "declared_statement"]].head(3).to_string())

# %% 8. Save the cleaned table and the cleaning log
KEEP = (
    ["code", "product_name", "ingredients_clean", "declared_statement", "had_statement",
     "had_html_markup", "n_ingredients", "n_allergens", "countries_tags", "is_india",
     "categories_tags", "additives_tags", "nova_group", "nutriscore_grade"]
    + NUTR + ALLERGEN_COLS + [f"trace_{n}" for n in ALLERGEN_TAGS]
    + ["diet_vegan", "diet_vegetarian", "diet_palm_oil", "nova_ok", "grade_ok"]
)
df[KEEP].to_parquet(f"data/processed/{OUTPUT_NAME}.parquet", index=False)
pd.DataFrame(log, columns=["step", "rows"]).to_csv(f"reports/{OUTPUT_NAME}_log.csv", index=False)
print(f"\nSaved data/processed/{OUTPUT_NAME}.parquet and reports/{OUTPUT_NAME}_log.csv")