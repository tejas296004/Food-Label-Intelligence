"""
pipeline.py: loads the trained models and turns label text (+ optional nutrition values) into a report.
The Streamlit app only does the UI; all logic lives here so it can be tested without a browser.
"""
from pathlib import Path
import numpy as np
import joblib
from scipy import sparse

import foodintel as fi


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X)
        if isinstance(s, list):
            s = np.column_stack([p[:, 1] if p.shape[1] == 2 else np.zeros(len(p)) for p in s])
        return s
    return model.decision_function(X)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def prepare_texts(full_text: str):
    """OCR/pasted label text -> (ingredients_clean, statement_clean)."""
    section = fi.extract_ingredient_section(full_text)
    ing, stmt = fi.clean_label_text(section)
    if not stmt:   # the "Contains / May contain" line may sit outside the ingredient block
        _, s2 = fi.split_statement(fi.strip_markup(full_text))
        stmt = fi.normalize(s2)
    return ing, stmt


class Predictor:
    def __init__(self, models_dir):
        d = Path(models_dir)
        self.allergen = joblib.load(d / "allergen_model.joblib")
        self.nova = joblib.load(d / "nova_model.joblib")
        self.grade = joblib.load(d / "grade_model.joblib")

    # -- individual models -------------------------------------------------------------
    def allergens(self, ing_clean: str):
        art = self.allergen
        text_aug = fi.augment_text(ing_clean)
        X = art["vectorizer"].transform([text_aug])
        s = _scores(art["model"], X)[0]
        thr = np.asarray(art["thresholds"])
        hits = fi.synonym_hits(ing_clean)
        rows = []
        for j, a in enumerate(art["labels"]):
            detected = bool(s[j] >= thr[j])
            triggers = []
            if detected and art.get("linear"):
                triggers = [w for w in fi.explain_linear(art["vectorizer"], art["model"], text_aug, j, 5) if not w.startswith("syn_")]
            if detected and not triggers:
                triggers = hits.get(a, [])
            conf = float(s[j]) if art["kind"] == "proba" else float(_sigmoid(s[j]))
            rows.append({"key": a, "label": fi.LABEL[a], "score": conf, "detected": detected, "triggers": triggers})
        return rows

    def nova_level(self, ing_clean: str, n_additives: int):
        art = self.nova
        Xt = art["vectorizer"].transform([fi.augment_text(ing_clean)])
        n_ing = ing_clean.count(",") + 1
        num = np.log1p(np.array([[n_ing, n_additives]], float)) / 4
        X = sparse.hstack([Xt, sparse.csr_matrix(num)]).tocsr()
        m = art["model"]
        pred = int(m.predict(X)[0]) + 1
        if hasattr(m, "predict_proba"):
            p = m.predict_proba(X)[0]
        else:
            z = m.decision_function(X)[0]
            e = np.exp(z - z.max()); p = e / e.sum()
        return pred, {i + 1: float(v) for i, v in enumerate(p)}

    def nutrition_grade(self, nutrition: dict):
        art = self.grade
        x = np.array([[nutrition[k] for k in art["features"]]], float)
        m = art["model"]
        pred = art["classes"][int(m.predict(x)[0])]
        probs = {c: float(v) for c, v in zip(art["classes"], m.predict_proba(x)[0])} if hasattr(m, "predict_proba") else {}
        return pred, probs

    # -- full report -------------------------------------------------------------------
    def analyze(self, ing_clean: str, stmt_clean: str, nutrition: dict | None, profile: dict, ocr_conf: float = 1.0):
        rows = self.allergens(ing_clean)
        predicted = {r["key"] for r in rows if r["detected"]}
        declared, may = fi.parse_statement(stmt_clean)
        status = dict(fi.check_declaration(predicted, declared, may, bool(stmt_clean)))
        for r in rows:
            r["status"] = status.get(r["key"], "")
        undeclared = {a for a, s in status.items() if s == "Possible undeclared allergen"}

        additives = fi.find_additives(ing_clean)
        nova_pred, nova_probs = self.nova_level(ing_clean, len(additives))
        sugar = fi.find_sugar_names(ing_clean)

        grade = None
        nut_ok = bool(nutrition) and fi.nutrition_is_plausible(nutrition)
        if nut_ok:
            gp, gprobs = self.nutrition_grade(nutrition)
            grade = {"grade": gp, "probs": gprobs, "traffic": fi.traffic_lights(nutrition)}

        low_conf = ocr_conf < 0.5 or len(ing_clean) < 15
        prof = dict(profile); prof["nutrition"] = nutrition if nut_ok else {}
        verdict, reasons = fi.personal_verdict(prof, predicted, may, undeclared, low_conf)
        return {"allergens": rows, "predicted": predicted, "declared": declared, "may_contain": may,
                "nova": {"level": nova_pred, "probs": nova_probs}, "grade": grade,
                "sugar_names": sugar, "additives": additives, "verdict": verdict, "reasons": reasons,
                "low_confidence": low_conf, "nutrition_ok": nut_ok}
