"""
foodintel.py: shared logic for the Packaged Food Intelligence System.
Used by the training notebook (04_modeling.ipynb) AND the Streamlit app, so training
and inference clean text in exactly the same way.

Data source for models: Open Food Facts contributors (ODbL), https://world.openfoodfacts.org
Traffic-light thresholds: UK Food Standards Agency front-of-pack guidance (per 100 g).
"""
import html
import re

ALLERGENS = ["gluten", "crustaceans", "eggs", "fish", "peanuts", "soy", "milk",
             "tree_nuts", "celery", "mustard", "sesame", "sulphites", "lupin", "molluscs"]
LABEL = {"gluten": "Gluten cereals", "crustaceans": "Crustaceans", "eggs": "Eggs", "fish": "Fish",
         "peanuts": "Peanuts", "soy": "Soy", "milk": "Milk", "tree_nuts": "Tree nuts", "celery": "Celery",
         "mustard": "Mustard", "sesame": "Sesame", "sulphites": "Sulphites", "lupin": "Lupin", "molluscs": "Molluscs"}
NUTR = ["energy_kcal_100g", "fat_100g", "saturated_fat_100g", "sugars_100g",
        "salt_100g", "fiber_100g", "proteins_100g", "carbohydrates_100g"]

# ----------------------------------------------------------------------------------------
# 1. Text cleaning (same rules as 02_cleaning.py)
# ----------------------------------------------------------------------------------------
_TAG_RE = re.compile(r"<[^>]+>")
_PCT_RE = re.compile(r"\d+(?:[.,]\d+)?\s*%")
_LEADING_RE = re.compile(r"^\s*ingredients?\s*[:\-]?\s*", re.I)
_LESS_OF_RE = re.compile(
    r"\bcontains?\s*(?:less\s+than\s*)?\d+(?:[.,]\d+)?\s*%\s*(?:or\s+less\s*)?(?:of\s*)?:?"
    r"|\bcontains?\s+one\s+or\s+more\s+of\s+the\s+following\s*:?", re.I)
_STATEMENT_RE = re.compile(
    r"\b(?:may\s+contain|can\s+contain|contains?\b(?!\s*:?\s*(?:\d|less\b|one\s+or\s+more))"
    r"|traces?\s+of|allergy\s+advice|allergen\s+(?:advice|information)|for\s+allergens?)", re.I)


def strip_markup(t: str) -> str:
    t = _TAG_RE.sub(" ", t)
    t = html.unescape(t).replace("_", " ")
    return re.sub(r"[\r\n]+", " ", t)


def split_statement(t: str):
    m = _STATEMENT_RE.search(t)
    if m and m.start() >= 15:
        return t[: m.start()], t[m.start():]
    return t, ""


def normalize(t: str) -> str:
    t = t.lower()
    t = _LEADING_RE.sub("", t)
    t = _LESS_OF_RE.sub(" ", t)
    t = _PCT_RE.sub(" ", t)
    t = re.sub(r"[()\[\]{}:;./\\|*]", ",", t)
    t = re.sub(r"[^a-z0-9, \-]", " ", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"(\s*,\s*)+", ", ", t)
    return t.strip(" ,")


def clean_label_text(raw: str):
    """Raw OCR/label text -> (ingredients_clean, declared_statement_clean)."""
    ing, stmt = split_statement(strip_markup(raw or ""))
    return normalize(ing), normalize(stmt)


def extract_ingredient_section(ocr_text: str) -> str:
    """Pick the 'Ingredients: ...' part out of a whole OCR'd label."""
    t = re.sub(r"[\r\n]+", " ", ocr_text or "")
    m = re.search(r"ingredients?\s*[:\-]?", t, re.I)
    if not m:
        return t
    rest = t[m.end():]
    stop = re.search(r"(nutrition(?:al)?\s+(?:information|facts)|nutritive\s+value|storage|best\s+before|"
                     r"manufactured\s+by|mfd|net\s+(?:wt|weight|qty)|fssai)", rest, re.I)
    return rest[: stop.start()] if stop else rest


# ----------------------------------------------------------------------------------------
# 2. Synonym map: technical names -> allergen groups (knowledge feature + explanation)
# ----------------------------------------------------------------------------------------
SYNONYMS = {
    "milk": ["whey", "casein", "caseinate", "lactose", "ghee", "butter", "cream", "cheese", "yogurt", "yoghurt",
             "curd", "paneer", "skimmed milk", "buttermilk", "lactalbumin", "lactoglobulin", "milk solids",
             "khoa", "khoya", "milk powder", "dairy"],
    "gluten": ["semolina", "durum", "spelt", "farina", "maida", "atta", "bulgur", "couscous", "seitan", "malt",
               "malt extract", "triticale", "wheat starch", "rava", "suji", "kamut", "einkorn", "emmer",
               "wheat", "barley", "rye", "oats", "oat"],
    "eggs": ["albumin", "albumen", "lysozyme", "mayonnaise", "meringue", "ovalbumin", "ovomucoid",
             "egg white", "egg yolk", "egg powder", "egg"],
    "soy": ["soya", "soy", "soybean", "soy lecithin", "lecithin", "tofu", "edamame", "miso", "tempeh",
            "textured vegetable protein", "hydrolysed vegetable protein", "e322"],
    "peanuts": ["peanut", "groundnut", "arachis", "monkey nuts"],
    "tree_nuts": ["almond", "cashew", "walnut", "hazelnut", "pecan", "pistachio", "macadamia", "brazil nut",
                  "marzipan", "praline", "nougat", "gianduja", "pine nut"],
    "fish": ["fish", "anchovy", "anchovies", "salmon", "tuna", "cod", "sardine", "fish sauce", "surimi",
             "worcestershire", "isinglass"],
    "crustaceans": ["shrimp", "prawn", "crab", "lobster", "crayfish", "krill", "langoustine"],
    "molluscs": ["squid", "oyster", "mussel", "clam", "scallop", "octopus", "snail", "abalone", "calamari"],
    "celery": ["celery", "celeriac", "celery salt", "celery seed"],
    "mustard": ["mustard", "mustard seed", "mustard flour", "mustard oil", "dijon", "mustard powder"],
    "sesame": ["sesame", "tahini", "til", "gingelly", "benne", "halvah", "halva"],
    "sulphites": ["sulphite", "sulfite", "sulphur dioxide", "sulfur dioxide", "metabisulphite", "metabisulfite",
                  "e220", "e221", "e222", "e223", "e224", "e225", "e226", "e227", "e228"],
    "lupin": ["lupin", "lupine", "lupin flour"],
}
_PLANT_BUTTER = re.compile(r"\b(?:cocoa|cacao|shea|peanut|nut|almond|cashew|mango|kokum|sal|illipe) butter\b")


def _group_regex(words):
    alt = "|".join(sorted((re.escape(w) for w in words), key=len, reverse=True))
    return re.compile(rf"\b(?:{alt})s?\b")


_SYN_RE = {g: _group_regex(ws) for g, ws in SYNONYMS.items()}


def synonym_hits(clean_text: str) -> dict:
    """{allergen: [matched words]} for the cleaned ingredient text."""
    t = _PLANT_BUTTER.sub(" ", clean_text)
    out = {}
    for g, rx in _SYN_RE.items():
        found = sorted({m.group(0) for m in rx.finditer(t)})
        if found:
            out[g] = found
    return out


def augment_text(clean_text: str) -> str:
    """Append canonical group tokens (syn_milk, syn_gluten...) so models see the synonym knowledge."""
    hits = synonym_hits(clean_text)
    return clean_text + " " + " ".join(f"syn_{g}" for g in hits) if hits else clean_text


# ----------------------------------------------------------------------------------------
# 3. Hidden sugar and additives
# ----------------------------------------------------------------------------------------
SUGAR_NAMES = [
    "sugar", "sucrose", "glucose", "fructose", "dextrose", "maltose", "lactose", "maltodextrin", "corn syrup",
    "glucose syrup", "glucose-fructose syrup", "high fructose corn syrup", "invert sugar", "invert syrup", "honey",
    "molasses", "jaggery", "treacle", "agave syrup", "agave", "maple syrup", "cane sugar", "brown sugar",
    "caramel", "fruit juice concentrate", "date syrup", "rice syrup", "malt syrup", "barley malt syrup",
    "palm sugar", "coconut sugar", "icing sugar", "powdered sugar", "liquid glucose", "cane juice", "gur",
]
_SUGAR_RE = re.compile(r"\b(?:" + "|".join(sorted((re.escape(s) for s in SUGAR_NAMES), key=len, reverse=True)) + r")\b")
_E_RE = re.compile(r"\be\s?-?(\d{3,4}[a-z]?)\b", re.I)


def find_sugar_names(clean_text: str):
    """Distinct sugar names (the longest match wins, so 'glucose syrup' is one name)."""
    return sorted({m.group(0) for m in _SUGAR_RE.finditer(clean_text)})


def find_additives(raw_or_clean_text: str):
    return sorted({"E" + m.group(1).upper() for m in _E_RE.finditer(raw_or_clean_text or "")})


# ----------------------------------------------------------------------------------------
# 4. Declared allergen statement ("Contains: milk, soy. May contain: nuts")
# ----------------------------------------------------------------------------------------
OBVIOUS = {
    "gluten": r"\b(?:wheat|barley|rye|oats?|spelt|kamut|triticale|gluten)\b",
    "crustaceans": r"\b(?:crustaceans?|shrimps?|prawns?|crabs?|lobsters?|crayfish)\b",
    "eggs": r"\beggs?\b",
    "fish": r"\b(?:fish|salmon|tuna|cod|anchov\w*|sardines?|mackerel|haddock)\b",
    "peanuts": r"\b(?:peanuts?|groundnuts?)\b",
    "soy": r"\b(?:soy|soya|soybeans?|soyabeans?)\b",
    "milk": r"\b(?:milk|dairy)\b",
    "tree_nuts": r"\b(?:nuts?|almonds?|cashews?|walnuts?|hazelnuts?|pecans?|pistachios?|macadamias?)\b",
    "celery": r"\bcelery\b",
    "mustard": r"\bmustard\b",
    "sesame": r"\bsesame\b",
    "sulphites": r"\b(?:sulph\w*|sulf\w*)\b",
    "lupin": r"\blupin\w*\b",
    "molluscs": r"\b(?:molluscs?|mollusks?|squid|oysters?|mussels?|clams?|octopus|snails?)\b",
}
_OBVIOUS_RE = {a: re.compile(p) for a, p in OBVIOUS.items()}


def _groups_in(text: str):
    return {a for a, rx in _OBVIOUS_RE.items() if rx.search(text)}


def parse_statement(statement_clean: str):
    """Return (declared_contains, declared_may_contain) as sets of allergen keys."""
    s = (statement_clean or "").lower()
    m = re.search(r"(?:may contain|can contain|traces? of)", s)
    contains, may = (s[: m.start()], s[m.start():]) if m else (s, "")
    return _groups_in(contains), _groups_in(may)


def check_declaration(predicted: set, declared: set, may_contain: set, statement_present: bool):
    """Compare model-predicted allergens with the label's own statement."""
    rows = []
    for a in sorted(predicted | declared | may_contain):
        if a in predicted and a in declared:
            status = "Consistent"
        elif a in predicted and a in may_contain:
            status = "Listed only as 'may contain'"
        elif a in predicted and statement_present:
            status = "Possible undeclared allergen"
        elif a in predicted:
            status = "Predicted (no statement found on label)"
        elif a in declared:
            status = "Declared but not predicted (review)"
        else:
            status = "Cross-contact warning only"
        rows.append((a, status))
    return rows


# ----------------------------------------------------------------------------------------
# 5. Nutrition table parsing (OCR text -> per 100 g values; the user can edit afterwards)
# ----------------------------------------------------------------------------------------
_NUM = r"(\d+(?:[.,]\d+)?)"
_NUTR_PATTERNS = {
    "energy_kcal_100g": rf"energy[^0-9]{{0,25}}{_NUM}\s*(?:kcal|cal)",
    "fat_100g": rf"(?<!saturated )(?<!trans )(?<!saturates )(?:total\s+)?fat[^0-9]{{0,15}}{_NUM}",
    "saturated_fat_100g": rf"(?:saturated(?:\s+fat)?|saturates)[^0-9]{{0,15}}{_NUM}",
    "carbohydrates_100g": rf"carbohydrates?[^0-9]{{0,15}}{_NUM}",
    "sugars_100g": rf"sugars?[^0-9]{{0,15}}{_NUM}",
    "fiber_100g": rf"(?:dietary\s+)?fib(?:er|re)[^0-9]{{0,15}}{_NUM}",
    "proteins_100g": rf"proteins?[^0-9]{{0,15}}{_NUM}",
    "salt_100g": rf"salt[^0-9]{{0,15}}{_NUM}",
}


def parse_nutrition(ocr_text: str) -> dict:
    t = (ocr_text or "").lower().replace(",", ".")
    out = {}
    for key, pat in _NUTR_PATTERNS.items():
        m = re.search(pat, t)
        out[key] = float(m.group(1)) if m else None
    if out["salt_100g"] is None:
        m = re.search(rf"sodium[^0-9]{{0,15}}{_NUM}\s*(mg|g)?", t)
        if m:
            val = float(m.group(1))
            sodium_g = val / 1000 if (m.group(2) or "mg") == "mg" else val
            out["salt_100g"] = round(sodium_g * 2.5, 3)
    return out


def nutrition_is_plausible(n: dict) -> bool:
    try:
        if any(n.get(k) is None for k in NUTR):
            return False
        if not (0 <= n["energy_kcal_100g"] <= 950):
            return False
        grams = [n[k] for k in NUTR[1:]]
        return (all(0 <= g <= 100 for g in grams) and n["saturated_fat_100g"] <= n["fat_100g"] + 0.5
                and n["sugars_100g"] <= n["carbohydrates_100g"] + 0.5)
    except (TypeError, KeyError):
        return False


# UK FSA front-of-pack thresholds per 100 g: (low_max, high_min)
FSA = {"fat_100g": (3.0, 17.5), "saturated_fat_100g": (1.5, 5.0), "sugars_100g": (5.0, 22.5), "salt_100g": (0.3, 1.5)}
FSA_NAME = {"fat_100g": "Fat", "saturated_fat_100g": "Saturated fat", "sugars_100g": "Sugars", "salt_100g": "Salt"}


def traffic_lights(n: dict) -> dict:
    out = {}
    for k, (low, high) in FSA.items():
        v = n.get(k)
        if v is None:
            continue
        out[k] = ("green" if v <= low else "red" if v > high else "amber", v)
    return out


# ----------------------------------------------------------------------------------------
# 6. Explanations and personal verdict
# ----------------------------------------------------------------------------------------
def explain_linear(vectorizer, ovr_model, text_aug: str, label_idx: int, k: int = 5):
    """Words that pushed a linear model toward label `label_idx` (coefficient * tf-idf)."""
    X = vectorizer.transform([text_aug])
    coef = ovr_model.estimators_[label_idx].coef_.ravel()
    contrib = X.multiply(coef).tocoo()
    names = vectorizer.get_feature_names_out()
    pairs = sorted(zip(contrib.col, contrib.data), key=lambda p: -p[1])
    return [names[c] for c, v in pairs[:k] if v > 0]


def personal_verdict(profile: dict, predicted: set, may_contain: set, undeclared: set, low_confidence: bool):
    """profile = {'allergies': [...keys], 'low_sugar': bool, 'low_salt': bool, 'nutrition': {...}}.
    Returns (verdict, [reasons])."""
    allergies = set(profile.get("allergies", []))
    reasons, verdict = [], "OK"
    hit = allergies & predicted
    if hit:
        verdict = "AVOID"
        reasons += [f"Contains {LABEL[a]} (on your allergy list)" for a in sorted(hit)]
    cross = (allergies & may_contain) - hit
    if cross:
        verdict = "AVOID" if verdict == "AVOID" else "CAUTION"
        reasons += [f"'May contain' warning for {LABEL[a]}" for a in sorted(cross)]
    und = allergies & undeclared
    if und:
        verdict = "AVOID" if verdict == "AVOID" else "CAUTION"
        reasons += [f"Possible undeclared {LABEL[a]}" for a in sorted(und)]
    n = profile.get("nutrition") or {}
    tl = traffic_lights(n)
    if profile.get("low_sugar") and tl.get("sugars_100g", ("", 0))[0] == "red":
        verdict = verdict if verdict in ("AVOID", "CAUTION") else "CAUTION"
        reasons.append(f"High sugar ({n['sugars_100g']:.1f} g per 100 g)")
    if profile.get("low_salt") and tl.get("salt_100g", ("", 0))[0] == "red":
        verdict = verdict if verdict in ("AVOID", "CAUTION") else "CAUTION"
        reasons.append(f"High salt ({n['salt_100g']:.2f} g per 100 g)")
    if low_confidence and verdict == "OK":
        verdict = "VERIFY"
        reasons.append("Text could not be read confidently. Please read the label yourself.")
    if verdict == "OK":
        reasons.append("No concerns found in the declared ingredients.")
    return verdict, reasons
