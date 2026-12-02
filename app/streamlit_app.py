"""
Streamlit app: AI-Based Packaged Food Intelligence System
Run from the project root:
    streamlit run app/streamlit_app.py
"""

import sys
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

import foodintel as fi
from pipeline import Predictor, prepare_texts


try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        print(
            "\nThis is a Streamlit app. Start it from the project folder with:\n"
            "    streamlit run app/streamlit_app.py\n"
            "(or: python -m streamlit run app/streamlit_app.py)\n"
        )
        sys.exit(0)
except ImportError:
    pass


# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Packaged Food Intelligence",
    page_icon="🥫",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --app-bg: #0b1120;
        --panel-bg: #111a2b;
        --panel-border: rgba(148, 163, 184, 0.18);
        --muted: #9aa9bd;
        --text: #edf3fb;
        --accent: #38bdf8;
        --accent-2: #818cf8;
    }

    .stApp {
        background:
            radial-gradient(ellipse at top left, rgba(56, 189, 248, 0.08), transparent 38%),
            var(--app-bg);
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #0e1727;
        border-right: 1px solid var(--panel-border);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    h1, h2, h3 {
        letter-spacing: -0.025em;
    }

    h1 {
        font-size: clamp(2rem, 3vw, 2.8rem) !important;
        font-weight: 800 !important;
        line-height: 1.15 !important;
    }

    h2 {
        font-weight: 750 !important;
    }

    h3 {
        font-weight: 700 !important;
    }

    p, li, label {
        line-height: 1.55;
    }

    .hero {
        padding: 1.6rem 1.8rem;
        border: 1px solid var(--panel-border);
        border-radius: 22px;
        background: linear-gradient(
            120deg,
            rgba(30, 41, 59, 0.96),
            rgba(17, 26, 43, 0.96)
        );
        margin-bottom: 1.25rem;
    }

    .hero-kicker {
        color: #7dd3fc;
        text-transform: uppercase;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        margin-bottom: 0.55rem;
    }

    .hero-subtitle {
        color: #bdc9d9;
        font-size: 1.02rem;
        max-width: 900px;
        margin-top: 0.75rem;
        margin-bottom: 0;
    }

    .section-heading {
        margin-top: 0.5rem;
        margin-bottom: 0.2rem;
    }

    .section-caption {
        color: var(--muted);
        margin-bottom: 1rem;
    }

    .panel {
        border: 1px solid var(--panel-border);
        background: rgba(17, 26, 43, 0.78);
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
    }

    .panel-label {
        color: #9fb0c7;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .verdict-card {
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-left: 6px solid var(--verdict-color);
        border-radius: 18px;
        padding: 1.2rem 1.4rem;
        background: linear-gradient(
            110deg,
            color-mix(in srgb, var(--verdict-color) 18%, #111a2b),
            #111a2b
        );
        margin: 0.6rem 0 1.3rem;
    }

    .verdict-title {
        color: var(--verdict-color);
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0 0 0.6rem;
    }

    .verdict-card ul {
        margin-bottom: 0;
        padding-left: 1.25rem;
    }

    .chip {
        display: inline-block;
        padding: 0.32rem 0.65rem;
        border-radius: 999px;
        margin: 0.2rem 0.25rem 0.2rem 0;
        font-size: 0.82rem;
        font-weight: 700;
        color: #111827;
    }

    .grade-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 68px;
        height: 68px;
        border-radius: 18px;
        color: white;
        font-size: 2rem;
        font-weight: 900;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.2);
    }

    .small-note {
        color: #9aa9bd;
        font-size: 0.86rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid var(--panel-border);
        background: rgba(30, 41, 59, 0.55);
        padding: 0.9rem 1rem;
        border-radius: 16px;
    }

    div[data-testid="stMetric"] label {
        color: #aab9cc !important;
    }

    .stButton > button {
        border-radius: 11px;
        min-height: 44px;
        font-weight: 700;
        transition: all 0.15s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        border-color: #7dd3fc;
    }

    button[data-baseweb="tab"] {
        font-weight: 700;
        padding-top: 0.8rem;
        padding-bottom: 0.8rem;
    }

    .stTextArea textarea,
    .stTextInput input,
    div[data-baseweb="select"] > div {
        border-radius: 11px !important;
    }

    div[data-testid="stFileUploader"] {
        border: 1px dashed rgba(148, 163, 184, 0.35);
        border-radius: 14px;
        padding: 0.5rem;
    }

    div[data-testid="stExpander"] {
        border: 1px solid var(--panel-border);
        border-radius: 14px;
    }

    hr {
        border-color: var(--panel-border);
    }

    @media (max-width: 700px) {
        .hero {
            padding: 1.2rem;
        }

        .block-container {
            padding-top: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

VERDICT_STYLE = {
    "AVOID": ("#f87171", "Avoid"),
    "CAUTION": ("#fbbf24", "Caution"),
    "VERIFY": ("#94a3b8", "Please verify manually"),
    "OK": ("#4ade80", "No concerns found"),
}

GRADE_COLORS = {
    "a": "#038141",
    "b": "#85bb2f",
    "c": "#e0ac00",
    "d": "#ee8100",
    "e": "#e63e11",
}

NOVA_NAMES = {
    1: "Unprocessed or minimally processed",
    2: "Processed culinary ingredient",
    3: "Processed food",
    4: "Ultra-processed food",
}

TL_COLORS = {
    "green": "#4ade80",
    "amber": "#fbbf24",
    "red": "#f87171",
}

SAMPLE = (
    "Ingredients: Wheat flour, sugar, skimmed milk powder, palm oil, glucose syrup, "
    "cocoa butter, soy lecithin (E322), raising agent (E500), flavouring. "
    "Contains: wheat, milk, soy. May contain nuts. "
    "Nutrition Information per 100 g: Energy 486 kcal, Total Fat 21 g, "
    "Saturated Fat 10 g, Carbohydrate 66 g, of which Sugars 31 g, "
    "Dietary Fibre 2.1 g, Protein 6.2 g, Sodium 310 mg"
)


# ---------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading analysis models...")
def load_predictor():
    return Predictor(ROOT / "models")


try:
    predictor = load_predictor()
except FileNotFoundError:
    st.error(
        "Models not found. Run `notebooks/04_modeling.ipynb` first. "
        "It saves the models into the `models/` folder."
    )
    st.stop()


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def load_into_state(full_text: str, conf: float, engine: str):
    """Prefill editable fields from OCR or pasted text."""
    ing, stmt = prepare_texts(full_text)
    nut = fi.parse_nutrition(full_text)

    st.session_state.update(
        {
            "full_text": full_text,
            "ocr_conf": conf,
            "engine": engine,
            "ing_text": ing,
            "stmt_text": stmt,
            "use_nut": fi.nutrition_is_plausible(nut),
        }
    )

    for key in fi.NUTR:
        st.session_state[f"nut_{key}"] = (
            float(nut[key]) if nut.get(key) is not None else 0.0
        )


def check_custom_ingredients(ingredient_text, statement_text, custom_terms):
    """Find custom terms in the ingredient text and allergen statement."""
    ingredient_text = ingredient_text.lower()
    statement_text = statement_text.lower()
    matches = []

    for term in custom_terms:
        term = term.strip().lower()

        if not term:
            continue

        # Whole-word or phrase match.
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"

        found_in_ingredients = bool(
            re.search(pattern, ingredient_text)
        )
        found_in_statement = bool(
            re.search(pattern, statement_text)
        )

        if found_in_ingredients or found_in_statement:
            locations = []

            if found_in_ingredients:
                locations.append("Ingredients")

            if found_in_statement:
                locations.append("Allergen statement")

            matches.append(
                {
                    "ingredient": term,
                    "locations": locations,
                }
            )

    return matches


def render_section_heading(title, caption=None):
    st.markdown(f'<h3 class="section-heading">{title}</h3>', unsafe_allow_html=True)

    if caption:
        st.markdown(
            f'<div class="section-caption">{caption}</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# Sidebar: user profile and custom checks
# ---------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Your profile")
    st.caption(
        "Optional settings for a more personal report. "
        "Leave these empty for a general analysis."
    )

    allergies = st.multiselect(
        "My allergies",
        options=fi.ALLERGENS,
        format_func=lambda allergen: fi.LABEL[allergen],
    )

    low_sugar = st.checkbox("I am limiting sugar")
    low_salt = st.checkbox("I am limiting salt")

    st.divider()

    st.markdown("### Custom ingredient checker")
    custom_terms_text = st.text_area(
        "Ingredients or allergens to check",
        placeholder="Example: mustard, coconut, corn",
        help="Enter terms separated by commas, semicolons, or new lines.",
        height=110,
    )

    st.caption(
        "These checks are additional to the built-in allergen list."
    )

    st.divider()

    st.markdown(
        """
        <div class="small-note">
        <b>Decision-support tool, not medical advice.</b><br>
        The app reads declared label text. Always check the original packaging.
        </div>
        """,
        unsafe_allow_html=True,
    )


profile = {
    "allergies": allergies,
    "low_sugar": low_sugar,
    "low_salt": low_salt,
}


# ---------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Food label analysis</div>
        <h1>🥫 Packaged Food Intelligence</h1>
        <p class="hero-subtitle">
            Read a packaged food label, review potential allergens, estimate
            processing level, and examine nutrition information in one place.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Input tabs
# ---------------------------------------------------------------------

tab_photo, tab_text = st.tabs(
    ["📷  Scan a label", "⌨️  Paste label text / demo"]
)


with tab_photo:
    render_section_heading(
        "Scan your food label",
        "Upload a clear image of the ingredients and nutrition information.",
    )

    with st.container(border=True):
        image_col, preview_col = st.columns([1.05, 0.95], gap="large")

        with image_col:
            uploaded_file = st.file_uploader(
                "Upload food label",
                type=["jpg", "jpeg", "png", "webp"],
                key="food_label_upload",
            )

            with st.expander("Or use your camera"):
                camera_file = st.camera_input(
                    "Take a photo of the label",
                    key="food_label_camera",
                )

            image_file = uploaded_file or camera_file

            if image_file:
                st.success("Image ready for analysis.")

                if st.button(
                    "Read label",
                    type="primary",
                    use_container_width=True,
                    key="read_label_button",
                ):
                    import ocr

                    with st.spinner("Reading the label..."):
                        try:
                            image = ocr.load_image(image_file)
                            text, confidence, engine, _ = ocr.run_ocr(image)

                            load_into_state(text, confidence, engine)
                            st.success("Label text extracted. Review it below.")

                        except Exception as error:
                            st.error(f"Could not read the label: {error}")
            else:
                st.info("Upload an image or take a photo to begin.")

        with preview_col:
            if image_file:
                st.image(
                    image_file,
                    caption="Uploaded label preview",
                    use_container_width=True,
                )
            else:
                st.markdown(
                    """
                    <div class="panel" style="
                        min-height: 300px;
                        display: flex;
                        flex-direction: column;
                        justify-content: center;
                        align-items: center;
                        text-align: center;
                        color: #9aa9bd;
                    ">
                        <div style="font-size: 2.5rem;">📷</div>
                        <b>Label preview</b>
                        <span class="small-note">
                            Your uploaded image will appear here.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


with tab_text:
    render_section_heading(
        "Paste label text",
        "Paste the ingredients, allergen statement, and nutrition information.",
    )

    pasted_text = st.text_area(
        "Label text",
        height=180,
        key="pasted",
        placeholder=(
            "Example: Ingredients: wheat flour, sugar...\n"
            "Contains: wheat, milk.\n"
            "Nutrition Information per 100 g: ..."
        ),
    )

    sample_col, analyze_col = st.columns([1, 1])

    with sample_col:
        if st.button(
            "Load sample label",
            use_container_width=True,
            key="load_sample_button",
        ):
            load_into_state(SAMPLE, 1.0, "sample text")
            st.rerun()

    with analyze_col:
        if st.button(
            "Use pasted text",
            type="primary",
            use_container_width=True,
            key="analyze_pasted_button",
        ):
            if pasted_text.strip():
                load_into_state(pasted_text, 1.0, "pasted text")
                st.rerun()
            else:
                st.warning("Paste label text first.")


# ---------------------------------------------------------------------
# Editable extracted text
# ---------------------------------------------------------------------

if "full_text" not in st.session_state:
    st.info(
        "Start by scanning a label or using the **Paste label text / demo** tab."
    )
    st.stop()


st.divider()
render_section_heading(
    "1. Review extracted text",
    "Correct OCR mistakes here before interpreting the results.",
)

confidence = st.session_state["ocr_conf"]
engine = st.session_state["engine"]

if engine in ("EasyOCR", "Tesseract"):
    if confidence < 0.5:
        st.warning(
            f"{engine} confidence: {confidence:.0%}. "
            "The extracted text may contain errors. Please review it carefully."
        )
    else:
        st.success(
            f"{engine} confidence: {confidence:.0%}. "
            "Please still check the extracted text against the package."
        )

ingredient_col, statement_col = st.columns([3, 2], gap="large")

with ingredient_col:
    ingredient_text = st.text_area(
        "Ingredients",
        key="ing_text",
        height=150,
        placeholder="Ingredient list...",
    )

with statement_col:
    statement_text = st.text_area(
        "Allergen statement (Contains / May contain)",
        key="stmt_text",
        height=150,
        placeholder="Contains: ... / May contain: ...",
    )


with st.expander("Review nutrition values per 100 g"):
    use_nutrition = st.checkbox(
        "Use nutrition values for the grade",
        key="use_nut",
    )

    nutrition_names = {
        "energy_kcal_100g": "Energy (kcal)",
        "fat_100g": "Fat (g)",
        "saturated_fat_100g": "Saturated fat (g)",
        "sugars_100g": "Sugars (g)",
        "salt_100g": "Salt (g)",
        "fiber_100g": "Fibre (g)",
        "proteins_100g": "Protein (g)",
        "carbohydrates_100g": "Carbohydrate (g)",
    }

    nutrition_cols = st.columns(4)

    for index, key in enumerate(fi.NUTR):
        with nutrition_cols[index % 4]:
            st.number_input(
                nutrition_names[key],
                min_value=0.0,
                step=0.1,
                format="%.2f",
                key=f"nut_{key}",
            )

    st.caption(
        "Enter values per 100 g. Some packages show per-serving values first."
    )


nutrition = (
    {key: st.session_state[f"nut_{key}"] for key in fi.NUTR}
    if use_nutrition
    else None
)


# ---------------------------------------------------------------------
# Run analysis
# ---------------------------------------------------------------------

ingredient_clean = fi.normalize(ingredient_text)
statement_clean = fi.normalize(statement_text)

if len(ingredient_clean) < 3:
    st.warning("No ingredient text found. Please enter or correct the ingredients above.")
    st.stop()


with st.spinner("Analyzing the label..."):
    result = predictor.analyze(
        ingredient_clean,
        statement_clean,
        nutrition,
        profile,
        confidence,
    )


# ---------------------------------------------------------------------
# Custom ingredient checker
# ---------------------------------------------------------------------

custom_terms = [
    term.strip()
    for term in re.split(r"[,;\n]+", custom_terms_text)
    if term.strip()
]

custom_matches = check_custom_ingredients(
    ingredient_text,
    statement_text,
    custom_terms,
)


st.divider()
render_section_heading(
    "Custom ingredient checker",
    "Check additional ingredients or allergens that are not in the built-in list.",
)

if not custom_terms:
    st.info(
        "Enter custom ingredients in the sidebar to check them against the label."
    )
elif st.button(
    "Check custom ingredients",
    type="primary",
    use_container_width=True,
    key="check_custom_button",
):
    if custom_matches:
        st.error("Potential match found in the label text.")

        for match in custom_matches:
            locations = ", ".join(match["locations"])
            st.markdown(
                f"- **{match['ingredient'].title()}** — found in: {locations}"
            )

        st.warning(
            "Verify the matching term on the original packaging. "
            "A text match is not a certified allergen test."
        )
    else:
        st.success(
            "No entered custom ingredients were detected in the available label text."
        )
        st.caption(
            "This does not confirm that the product is safe. "
            "The result depends on the completeness and accuracy of the label text."
        )


# ---------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------

st.divider()
render_section_heading(
    "2. Analysis report",
    "Review the overall result, allergen findings, processing estimate, and nutrition.",
)

verdict_color, verdict_title = VERDICT_STYLE[result["verdict"]]
reason_list = "".join(f"<li>{reason}</li>" for reason in result["reasons"])

st.markdown(
    f"""
    <div class="verdict-card" style="--verdict-color: {verdict_color};">
        <div class="verdict-title">{verdict_title}</div>
        <ul>{reason_list}</ul>
    </div>
    """,
    unsafe_allow_html=True,
)

if not allergies:
    st.caption(
        "No allergies selected. This is a general report. "
        "Select allergies in the sidebar for a personal verdict."
    )


# ---------------------------------------------------------------------
# Report columns
# ---------------------------------------------------------------------

allergen_col, processing_col = st.columns([1.15, 0.85], gap="large")


with allergen_col:
    with st.container(border=True):
        render_section_heading("Allergen findings")

        detected_allergens = [
            row for row in result["allergens"] if row["detected"]
        ]

        if detected_allergens:
            chips = "".join(
                (
                    '<span class="chip" '
                    'style="background:#fecaca;">'
                    f'{row["label"]}</span>'
                )
                for row in detected_allergens
            )
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.info("No allergens detected in the ingredient text.")

        show_all = st.checkbox("Show all 14 allergens", key="show_all_allergens")

        rows = [
            row
            for row in result["allergens"]
            if show_all or row["detected"] or row["status"]
        ]

        if rows:
            table = pd.DataFrame(
                {
                    "Allergen": [row["label"] for row in rows],
                    "Confidence": [row["score"] for row in rows],
                    "Detected": [
                        "Yes" if row["detected"] else "No"
                        for row in rows
                    ],
                    "Triggered by": [
                        ", ".join(row["triggers"])
                        for row in rows
                    ],
                    "Label check": [row["status"] for row in rows],
                }
            )

            st.dataframe(
                table,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.2f",
                    )
                },
            )

        undeclared = [
            row["label"]
            for row in result["allergens"]
            if row["status"] == "Possible undeclared allergen"
        ]

        if undeclared:
            st.warning(
                "Possible undeclared allergen(s): "
                + ", ".join(undeclared)
                + ". They appear in the ingredients but not in the label's "
                "own allergen statement."
            )


with processing_col:
    with st.container(border=True):
        render_section_heading("Processing level")

        nova_level = result["nova"]["level"]

        st.metric(
            "NOVA group",
            f"NOVA {nova_level}",
            NOVA_NAMES[nova_level],
            delta_color="off",
        )

        nova_probabilities = pd.Series(
            {
                f"NOVA {key}": value
                for key, value in result["nova"]["probs"].items()
            }
        )

        st.bar_chart(nova_probabilities, height=180)

    with st.container(border=True):
        render_section_heading("Nutrition grade")

        grade_result = result["grade"]

        if grade_result:
            grade = grade_result["grade"]

            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:1rem;">
                    <div class="grade-badge"
                         style="background:{GRADE_COLORS[grade]};">
                        {grade.upper()}
                    </div>
                    <div>
                        <b>Nutrition grade</b><br>
                        <span class="small-note">
                            Estimated from the entered per-100 g values
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            traffic_chips = "".join(
                (
                    '<span class="chip" '
                    f'style="background:{TL_COLORS[color]};">'
                    f'{fi.FSA_NAME[key]}: {value:.1f} g · {color}'
                    "</span>"
                )
                for key, (color, value) in grade_result["traffic"].items()
            )

            st.markdown(traffic_chips, unsafe_allow_html=True)
            st.caption(
                "Traffic lights use UK Food Standards Agency per-100 g thresholds."
            )
        else:
            st.info(
                "Enter plausible nutrition values and enable the nutrition grade "
                "to calculate a grade."
            )


# ---------------------------------------------------------------------
# Additional findings
# ---------------------------------------------------------------------

sugar_col, additives_col = st.columns(2, gap="large")

with sugar_col:
    with st.container(border=True):
        render_section_heading("Hidden sugar")

        if result["sugar_names"]:
            sugar_count = len(result["sugar_names"])
            st.write(
                f"Sugar appears under **{sugar_count} name"
                f"{'s' if sugar_count != 1 else ''}**:"
            )
            st.write(", ".join(result["sugar_names"]))
        else:
            st.write("No added-sugar names found.")


with additives_col:
    with st.container(border=True):
        render_section_heading("Additives")

        if result["additives"]:
            st.write(", ".join(result["additives"]))
        else:
            st.write("No E-numbers found.")


# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------

st.divider()

st.markdown(
    """
    <div class="small-note">
        This tool supports your decision. It is not medical advice or a certified
        allergen test, and it only reads information printed on the label.
        Models trained on Open Food Facts (ODbL). Always read the original packaging.
    </div>
    """,
    unsafe_allow_html=True,
)