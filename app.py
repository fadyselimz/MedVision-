from pathlib import Path
import html
import hashlib
import re
from io import BytesIO
from sklearn.utils.validation import check_is_fitted
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# -----------------------------------------------------------------------------
# Clinical Insight — three-page medical AI interface
# Requires Streamlit >= 1.39 (uses st.container(key=...) for the styled panels).
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Clinical Insight | Medical AI",
    page_icon="✿",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
NUM_DIR = BASE_DIR / "part_a_numerical"
IMG_DIR = BASE_DIR / "part_b_images"
TXT_DIR = BASE_DIR / "part_c_text"
NUM_DATA = NUM_DIR / "insurance.csv"
TEXT_DATA = TXT_DIR / "data" / "medical_text_cleaned.csv"
NUM_MODELS = {
    "Ensemble Model": NUM_DIR / "models" / "insurance_model.joblib",
    "Linear Regression": NUM_DIR / "models" / "linear_regression_model.joblib",
    "KNN Regression": NUM_DIR / "models" / "knn_model.joblib",
}
NUM_PREPROCESSOR = NUM_DIR / "models" / "insurance_preprocessor.joblib"
IMG_MODELS = {
    "Ensemble Model": IMG_DIR / "models" / "ensemble.joblib",
    "Logistic Regression": IMG_DIR / "models" / "logistic_regression.joblib",
    "KNN Classification": IMG_DIR / "models" / "knn.joblib",
    "K-Means Clustering": IMG_DIR / "models" / "kmeans.joblib",
}
TEXT_VECTORIZER = TXT_DIR / "models" / "tfidf_vectorizer.joblib"
TEXT_MODELS = {
    "Linear SVM": TXT_DIR / "models" / "text_linear_svm.joblib",
    "Logistic Regression": TXT_DIR / "models" / "text_logreg.joblib",
    "Soft Voting Ensemble": TXT_DIR / "models" / "text_ensemble.joblib",
    "Logistic Regression from Scratch (Bonus)": TXT_DIR / "models" / "text_logreg_scratch.joblib",
}


# Same palette as before: lavender frame, medical blue panels, violet actions, ivory report.
PALETTE = {
    "lavender": "#CBC8F4",
    "blue": "#5579D6",
    "blue_dark": "#345AAB",
    "purple": "#7251D5",
    "purple_light": "#8B72E8",
    "paper": "#F8F8FC",
    "ink": "#1D2345",
    "muted": "#68708E",
    "green": "#26AE68",
    "red": "#C4473C",
}

st.markdown(
    """
    <style>
    :root { --lav:#CBC8F4; --blue:#5579D6; --blue2:#345AAB; --violet:#7251D5;
            --paper:#F8F8FC; --ink:#1D2345; --muted:#68708E;
            --glass:rgba(255,255,255,.58); --glass-line:rgba(255,255,255,.75);
            --shadow:0 18px 40px -20px rgba(52,90,171,.45); }
    html, body, [class*="css"] { font-family:'DM Sans','Segoe UI',Arial,sans-serif; }

    /* ---------- page background: soft lavender → blue with a pink glow ---------- */
    .stApp { color:var(--ink); background-attachment:fixed;
      background:
        radial-gradient(900px 520px at 88% -4%, rgba(255,214,232,.70), transparent 62%),
        radial-gradient(820px 620px at -4% 8%, rgba(203,200,244,.95), transparent 60%),
        linear-gradient(165deg,#DCD9F7 0%,#BDC7F0 50%,#A4B7EA 100%); }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stToolbar"] { right:1rem; }
    .block-container { max-width:1400px; padding:1.4rem 2rem 3rem; }

    /* ---------- sidebar ---------- */
    section[data-testid="stSidebar"] { background:rgba(255,255,255,.5); backdrop-filter:blur(20px);
      border-right:1px solid rgba(255,255,255,.7); }
    section[data-testid="stSidebar"] > div { padding-top:1.4rem; }
    [data-testid="stSidebar"] [role="radiogroup"] { gap:.3rem; }
    [data-testid="stSidebar"] [role="radiogroup"] label { width:100%;border-radius:12px;padding:.7rem 1rem;
      font-weight:700;color:#4A5278;transition:background .15s; }
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display:none; }
    [data-testid="stSidebar"] [role="radiogroup"] label p { font-size:15px;letter-spacing:.1px; }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(255,255,255,.55); }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#fff;color:#4A32A8;
      box-shadow:inset 3px 0 0 #7251D5, 0 8px 18px -12px rgba(114,81,213,.55); }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:#4A32A8;font-weight:700; }
    .brand-mark { width:48px;height:48px;border-radius:16px;background:linear-gradient(140deg,#8064E8,#6346C9);
      color:white;display:flex;align-items:center;justify-content:center;font-size:25px;font-weight:700;
      box-shadow:0 8px 18px #7251D544;margin:0 auto 10px; }
    .brand-name { text-align:center;font-weight:900;letter-spacing:.4px;color:#29305B;font-size:17px; }
    .brand-sub { text-align:center;color:#7A7FA3;font-size:10px;letter-spacing:1.5px;margin-bottom:22px; }
    .lung-card { margin-top:30px;border-radius:22px;padding:26px 20px 22px;display:flex;justify-content:center;
      background:linear-gradient(150deg,#5579D6 0%,#7251D5 100%);box-shadow:0 16px 30px -18px rgba(69,60,170,.7); }
    .lung-card svg { width:112px;height:112px; }

    /* ---------- hero ---------- */
    .hero { display:grid;grid-template-columns:1.2fr 1fr;gap:28px;align-items:end;margin:2px 0 26px; }
    .hero-chip { display:inline-flex;align-items:center;gap:8px;background:#fff;color:var(--ink);border-radius:999px;
      padding:6px 15px;font-size:12.5px;font-weight:700;box-shadow:0 8px 18px -10px rgba(52,90,171,.5); }
    .hero-chip i { width:7px;height:7px;border-radius:50%;background:#26AE68;display:inline-block; }
    .hero-title { font-family:'Libre Baskerville',Georgia,serif;font-size:clamp(28px,3.3vw,44px);line-height:1.14;
      color:#1D2345;font-weight:700;letter-spacing:-.5px;margin:16px 0 0; }
    .hero-title span { display:block;font-weight:700;font-style:italic;color:#4A5BB0; }
    .hero-blurb { max-width:46ch;color:#4A5278;font-size:15px;line-height:1.65;margin:14px 0 0; }
    .stat-row { display:grid;grid-template-columns:repeat(3,1fr);gap:12px; }
    .stat { background:var(--glass);backdrop-filter:blur(14px);border:1px solid var(--glass-line);
      border-radius:22px;padding:16px 16px 14px;box-shadow:var(--shadow); }
    .stat b { display:block;font-size:22px;font-weight:900;color:var(--ink);line-height:1.2; }
    .stat small { display:block;margin-top:4px;color:var(--muted);font-size:12px;line-height:1.35; }

    /* ---------- main panels (st.container(key=...)) ---------- */
    div[class*="st-key-blue_"] { background:linear-gradient(150deg,#5579D6 0%,#7B97E8 100%);border-radius:28px;
      padding:30px 28px 28px;color:white;min-height:470px;box-shadow:var(--shadow);
      border:1px solid rgba(255,255,255,.4); }
    div[class*="st-key-paper_"] { background:rgba(248,248,252,.93);border-radius:28px;padding:30px 30px 28px;
      min-height:470px;color:var(--ink);box-shadow:var(--shadow);border:1px solid rgba(255,255,255,.85); }
    .panel-heading { display:flex;align-items:center;gap:13px;margin-bottom:6px; }
    .panel-icon { font-size:32px;line-height:1; }
    .panel-title { font-size:21px;font-weight:900;color:white;line-height:1.2; }
    .panel-subtitle { font-size:14px;color:#F0F3FF;margin:2px 0 14px 45px; }
    .report-title { font-family:'Libre Baskerville',Georgia,serif;font-size:21px;font-weight:700;color:var(--ink);
      display:flex;align-items:center;gap:11px;margin-bottom:6px; }
    .report-rule { border:0;border-top:1px solid #D9DCEF;margin:14px 0; }
    .report-row { display:grid;grid-template-columns:95px 1fr;gap:8px;margin:7px 0;font-family:'Libre Baskerville',Georgia,serif;
      font-size:15px;color:var(--ink); }
    .report-key { font-weight:700; }
    .report-value { overflow-wrap:anywhere; }
    .result-box { display:inline-block;background:#E9EAF8;border-radius:16px;padding:14px 24px;margin-top:2px; }
    .result-label { font-size:13px;color:#242B51; }
    .result-value { font-size:29px;color:#1E2448;font-weight:700;line-height:1.25; }
    .stamp { display:inline-block;border:2px solid #C4473C;color:#C4473C;border-radius:7px;
      font-weight:900;font-size:18px;letter-spacing:1px;padding:5px 12px;transform:rotate(-10deg); }
    .stamp-round { width:96px;height:96px;border:2px solid #C4473C;color:#C4473C;border-radius:50%;
      display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:900;letter-spacing:.6px;
      transform:rotate(-12deg);margin-top:-6px; }
    .query-pill { background:#E9EAF8;color:#242B51;border-radius:14px;padding:9px 14px;display:inline-block;
      font-family:'Libre Baskerville',Georgia,serif;max-width:100%;overflow-wrap:anywhere;line-height:1.6; }
    .small-muted { color:#777F9F;font-size:12px; }
    .success-dot { width:34px;height:34px;border-radius:50%;background:#27B36A;color:white;display:flex;
      align-items:center;justify-content:center;font-size:20px;font-weight:700;flex:none; }
    .result-card { display:flex;align-items:center;gap:14px;background:white;border-radius:18px;padding:16px 18px;
      box-shadow:0 10px 24px -16px rgba(52,90,171,.5); }

    /* empty state: fills the report panel before there is a result */
    .empty { display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;
      gap:8px;padding:54px 10px 36px; }
    .empty-ring { width:92px;height:92px;border-radius:50%;border:1.5px dashed #A9B3E8;display:flex;
      align-items:center;justify-content:center;font-size:34px;color:#7251D5;margin-bottom:8px;
      background:radial-gradient(circle,#fff 0%,#ECEBFB 100%); }
    .empty-title { color:var(--ink);font-size:16px;font-weight:700; }
    .empty-text { max-width:34ch;color:var(--muted);font-size:13.5px;line-height:1.6; }

    /* ---------- insight cards under the panels ---------- */
    .insights { display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:22px; }
    .insight { background:var(--glass);backdrop-filter:blur(14px);border:1px solid var(--glass-line);
      border-radius:24px;padding:20px 22px;box-shadow:var(--shadow); }
    .insight-icon { width:36px;height:36px;border-radius:12px;background:linear-gradient(140deg,#8064E8,#6346C9);
      color:white;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:15px;margin-bottom:12px; }
    .insight-title { font-size:15px;font-weight:700;color:var(--ink);margin-bottom:5px; }
    .insight-text { font-size:13.5px;color:#4F5879;line-height:1.6; }
    .meter { position:relative;height:8px;background:#DDE1F6;border-radius:999px;overflow:hidden;margin-top:14px; }
    .meter > i { display:block;height:100%;background:linear-gradient(90deg,#5579D6,#8B72E8);border-radius:999px; }
    .meter.mid::after { content:"";position:absolute;left:50%;top:0;bottom:0;width:2px;background:#fff; }

    /* ---------- widgets inside the blue panel ---------- */
    div[class*="st-key-blue_"] [data-testid="stWidgetLabel"] p,
    div[class*="st-key-blue_"] label p { color:#fff!important;font-weight:700;font-size:13.5px; }
    div[class*="st-key-blue_"] div[data-baseweb="input"],
    div[class*="st-key-blue_"] div[data-baseweb="base-input"],
    div[class*="st-key-blue_"] div[data-baseweb="select"] > div,
    div[class*="st-key-blue_"] div[data-baseweb="textarea"] { background:rgba(255,255,255,.96)!important;
      border:0!important;border-radius:13px!important; }
    div[class*="st-key-blue_"] input, div[class*="st-key-blue_"] textarea,
    div[class*="st-key-blue_"] div[data-baseweb="select"] * { color:var(--ink)!important; }
    [data-testid="stForm"] { border:0!important;padding:0!important; }
    [data-testid="stFileUploaderDropzone"] { background:rgba(255,255,255,.14);border:1.5px dashed rgba(255,255,255,.65);
      border-radius:20px;padding:26px 16px; }
    [data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploaderFile"] * { color:#fff; }
    [data-testid="stFileUploaderDropzone"] button { background:#fff;border:0;border-radius:999px;font-weight:700; }
    [data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * { color:#6346C9!important; }
    [data-testid="stImage"] img { border-radius:18px; }

    .stButton > button, .stFormSubmitButton > button { background:linear-gradient(90deg,#7251D5,#7959DE);color:white;
      border:0;border-radius:999px;font-weight:700;height:46px;box-shadow:0 10px 20px -10px rgba(114,81,213,.8); }
    .stButton > button:hover, .stFormSubmitButton > button:hover { color:white;border:0;background:#6245C6; }
    .stButton > button *, .stFormSubmitButton > button * { color:inherit; }
    div[class*="st-key-chips"] .stButton > button { background:rgba(255,255,255,.2);border:1px solid rgba(255,255,255,.55);
      box-shadow:none;height:auto;min-height:0;padding:.4rem .6rem;font-size:12.5px;font-weight:700; }
    div[class*="st-key-chips"] .stButton > button:hover { background:rgba(255,255,255,.34); }

    @media(max-width:1000px) {
      .hero { grid-template-columns:1fr; }
      .insights { grid-template-columns:1fr; }
      div[class*="st-key-blue_"], div[class*="st-key-paper_"] { min-height:auto; }
    }

    /* Stronger typography across all three pages; no external font download. */
    .stApp, .stApp p, .stApp li,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stCaptionContainer"] { font-weight:600; }
    .hero-title, .report-title, .panel-title, .brand-name,
    .result-value, .stat b { font-weight:900; }
    .hero-title span { font-weight:700; }
    .hero-blurb, .panel-subtitle, .stat small, .brand-sub,
    .report-row, .report-value, .query-pill, .empty-text,
    .insight-text, .small-muted, .result-card { font-weight:600; }
    .hero-chip, .report-key, .result-label, .empty-title,
    .insight-title { font-weight:800; }
    .stApp [data-testid="stMarkdownContainer"] strong,
    .stApp [data-testid="stMarkdownContainer"] b { font-weight:800; }
    section[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight:700; }
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { font-weight:800; }
    div[class*="st-key-blue_"] [data-testid="stWidgetLabel"] p,
    div[class*="st-key-blue_"] label p { font-weight:700; }
    .stApp input, .stApp textarea,
    .stApp [data-baseweb="select"] [role="combobox"],
    .stApp [data-baseweb="select"] [data-testid="stMarkdownContainer"] { font-weight:600; }
    .stApp [data-baseweb="select"] > div { font-weight:700; }
    .stButton > button, .stFormSubmitButton > button,
    .stButton > button p, .stFormSubmitButton > button p,
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] button p { font-weight:800; }
    div[class*="st-key-chips"] .stButton > button,
    div[class*="st-key-chips"] .stButton > button p { font-weight:700; }
    .stApp [data-testid="stExpander"] summary p { font-weight:700; }

    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data / model helpers — inference only, matching the training notebooks
# -----------------------------------------------------------------------------
def add_insurance_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    smoker_flag = (data["smoker"].astype(str).str.lower() == "yes").astype(int)
    data["obese_smoker"] = ((smoker_flag == 1) & (data["bmi"] >= 30)).astype(int)
    data["smoker_age"] = smoker_flag * data["age"]
    data["bmi_smoker"] = smoker_flag * data["bmi"]
    return data


@st.cache_resource(show_spinner=False)
def _load_artifact(path: str, modified_ns: int, size: int):
    # Only load trusted artifacts supplied by the project team.
    return joblib.load(path)


def load_artifact(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved artifact: {path.relative_to(BASE_DIR)}")
    info = path.stat()
    return _load_artifact(str(path), info.st_mtime_ns, info.st_size)


def fitted(path: Path):
    obj = load_artifact(path)
    check_is_fitted(obj)
    return obj


def get_numerical_model(name):
    model = fitted(NUM_MODELS[name])
    prep = fitted(NUM_PREPROCESSOR)
    return prep, model


def predict_numerical(record, name):
    prep, model = get_numerical_model(name)
    features = prep.transform(add_insurance_features(record))
    if features.shape[1] != 11 or getattr(model, "n_features_in_", None) != 11:
        raise ValueError("Expected 11 features from the latest numerical notebook. Check model and preprocessor versions.")
    value = float(model.predict(features)[0])
    if not np.isfinite(value):
        raise ValueError("Model returned a non-finite estimate.")
    return value


STOPWORDS = set(ENGLISH_STOP_WORDS) - {"no", "not", "nor"}


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(word for word in text.split()
                    if word not in STOPWORDS and len(word) > 1)


def prepare_text_features(query):
    cleaned = preprocess_text(query)
    if not cleaned:
        raise ValueError("No usable English words remain after text preprocessing.")
    vectorizer = fitted(TEXT_VECTORIZER)
    features = vectorizer.transform([cleaned])
    if features.nnz == 0:
        raise ValueError("None of the words match the trained vocabulary. Try a more specific English clinical note.")
    return features


def predict_text_features(features, name):
    if name == "Logistic Regression from Scratch (Bonus)":
        # The bonus notebook saves parameters, not a scikit-learn estimator.
        artifact = load_artifact(TEXT_MODELS[name])
        weights = np.asarray(artifact["weights"], dtype=float)
        bias = np.asarray(artifact["bias"], dtype=float)
        classes = np.asarray(artifact["classes"])
        if weights.shape != (features.shape[1], len(classes)) or bias.shape != (len(classes),):
            raise ValueError("Scratch model and TF-IDF dimensions do not match.")
        scores = np.asarray(features @ weights + bias, dtype=float)[0]
        exp_scores = np.exp(scores - np.max(scores))
        values = exp_scores / exp_scores.sum()
        idx = int(np.argmax(values))
        prediction = classes[idx]
        kind = "probability"
    else:
        model = fitted(TEXT_MODELS[name])
        if features.shape[1] != getattr(model, "n_features_in_", None):
            raise ValueError("TF-IDF and classifier feature counts do not match. Use artifacts from the same training run.")
        classes = np.asarray(model.classes_)
        prediction = model.predict(features)[0]
        idx = list(classes).index(prediction)
        if hasattr(model, "predict_proba"):
            values = np.asarray(model.predict_proba(features)[0], dtype=float)
            kind = "probability"
        elif hasattr(model, "decision_function"):
            values = np.asarray(model.decision_function(features), dtype=float)
            # Binary LinearSVC returns a single signed margin; multiclass returns one per class.
            if values.size == 1 and len(classes) == 2:
                margin = float(values.ravel()[0])
                values = np.array([-margin, margin])
            else:
                values = values.reshape(-1)
            kind = "decision_score"
        else:
            raise ValueError("The classifier does not expose class probabilities or decision scores.")
    if values.shape != classes.shape or not np.isfinite(values).all():
        raise ValueError("Invalid classifier scores or class mapping.")
    order = np.argsort(-values, kind="stable")
    ranked = [(str(classes[i]), float(values[i])) for i in order]
    return {
        "label": str(prediction),
        "confidence": float(values[idx]) if kind == "probability" else None,
        "kind": kind,
        "ranked": ranked,
        "model": name,
    }


def predict_text(query, name):
    return predict_text_features(prepare_text_features(query), name)


def compare_text_models(features, selected_name, selected_result):
    results = {selected_name: selected_result}
    errors = {}
    for name in TEXT_MODELS:
        if name == selected_name:
            continue
        try:
            results[name] = predict_text_features(features, name)
        except Exception as exc:
            errors[name] = str(exc)
    return results, errors


def decode_image_label(prediction, artifact):
    encoder = artifact.get("label_encoder")
    if encoder is not None:
        return str(encoder.inverse_transform([int(prediction)])[0])
    if isinstance(prediction, (int, np.integer)):
        classes = artifact["classes"]
        if not 0 <= int(prediction) < len(classes):
            raise ValueError("Image class index is outside the saved class mapping.")
        return str(classes[int(prediction)])
    return str(prediction)


def predict_image(uploaded_file, artifact, name):
    if not isinstance(artifact, dict):
        raise ValueError("Expected the saved image-model bundle from the corresponding notebook.")
    # Logistic Regression uses raw pixels; KNN, K-Means and Ensemble save their
    # selected normalization flag. Never fit preprocessing during inference.
    img_size = tuple(artifact["img_size"])
    image_norm = False if name == "Logistic Regression" else bool(artifact["image_norm"])
    with Image.open(uploaded_file) as source:
        img = source.convert("L").resize(img_size)
    features = (np.asarray(img, dtype=np.float32) / 255.0).reshape(1, -1)
    if image_norm:
        features = (features - features.mean(axis=1, keepdims=True)) / (features.std(axis=1, keepdims=True) + 1e-6)

    if name == "K-Means Clustering":
        # 04Kmeans.ipynb: raw/normalized pixels -> fitted PCA -> optional L2
        # -> fitted K-Means -> cluster-to-class mapping learned on training labels.
        from sklearn.preprocessing import normalize
        pca = artifact["pca"]
        model = artifact["kmeans"]
        check_is_fitted(pca)
        check_is_fitted(model)
        if features.shape[1] != pca.n_features_in_:
            raise ValueError("Image feature count does not match the saved K-Means PCA.")
        projected = pca.transform(features)
        if artifact["l2_normalize"]:
            projected = normalize(projected, norm="l2")
        cluster = int(model.predict(projected)[0])
        prediction = artifact["cluster_to_label"][cluster]
        return img, decode_image_label(prediction, artifact), None, cluster

    # KNN and Ensemble artifacts contain the complete fitted pipelines.
    # Logistic Regression directly accepts the flattened raw pixels.
    model = artifact["model"]
    check_is_fitted(model)
    if features.shape[1] != getattr(model, "n_features_in_", None):
        raise ValueError("The saved image model does not accept these flattened pixels. Check the artifact and preprocessing.")
    prediction = model.predict(features)[0]
    label = decode_image_label(prediction, artifact)
    confidence = None
    if hasattr(model, "predict_proba"):
        idx = list(model.classes_).index(prediction)
        confidence = float(model.predict_proba(features)[0, idx])
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Image model returned an invalid probability.")
    return img, label, confidence, None


def clear_result(key):
    st.session_state.pop(key, None)


def model_status(paths):
    missing = [str(p.relative_to(BASE_DIR)) for p in paths if not p.is_file()]
    if missing:
        st.warning("Missing saved files: " + ", ".join(missing))
    return not missing


# -----------------------------------------------------------------------------
# Light-weight dataset stats (used only for the hero + insight cards)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def insurance_stats():
    if not NUM_DATA.exists():
        return None
    try:
        data = pd.read_csv(NUM_DATA).drop_duplicates().dropna()
        smoker = data["smoker"].astype(str).str.lower()
        smoker_avg = float(data.loc[smoker == "yes", "charges"].mean())
        non_avg = float(data.loc[smoker == "no", "charges"].mean())
        return {
            "records": int(len(data)),
            "avg": float(data["charges"].mean()),
            "smoker_avg": smoker_avg,
            "non_avg": non_avg,
            "ratio": smoker_avg / non_avg if non_avg else None,
        }
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def text_stats():
    if not TEXT_DATA.exists():
        return None
    try:
        frame = pd.read_csv(TEXT_DATA, usecols=["transcription", "medical_specialty"]).dropna()
        return {
            "records": int(len(frame)),
            "specialties": int(frame["medical_specialty"].astype(str).str.strip().nunique()),
        }
    except Exception:
        return None


# -----------------------------------------------------------------------------
# UI building blocks
# -----------------------------------------------------------------------------
def esc(value) -> str:
    return html.escape(str(value))


def render_hero(chip: str, title: str, accent: str, blurb: str, stats: list[tuple[str, str]]):
    cards = "".join(f'<div class="stat"><b>{esc(v)}</b><small>{esc(label)}</small></div>' for v, label in stats)
    st.markdown(
        f'<div class="hero"><div><span class="hero-chip"><i></i>{esc(chip)}</span>'
        f'<div class="hero-title">{esc(title)}<span>{esc(accent)}</span></div>'
        f'<div class="hero-blurb">{esc(blurb)}</div></div>'
        f'<div class="stat-row">{cards}</div></div>',
        unsafe_allow_html=True,
    )


def render_insights(cards: list[tuple]):
    """cards: (icon, title, text, meter_percent | None, meter_has_midpoint)"""
    parts = []
    for icon, title, text, meter, mid in cards:
        bar = ""
        if meter is not None:
            bar = f'<div class="meter{" mid" if mid else ""}"><i style="width:{max(3, min(100, meter)):.0f}%"></i></div>'
        parts.append(
            f'<div class="insight"><div class="insight-icon">{esc(icon)}</div>'
            f'<div class="insight-title">{esc(title)}</div><div class="insight-text">{esc(text)}</div>{bar}</div>'
        )
    st.markdown('<div class="insights">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def render_empty(icon: str, title: str, text: str):
    st.markdown(
        f'<div class="empty"><div class="empty-ring">{esc(icon)}</div>'
        f'<div class="empty-title">{esc(title)}</div><div class="empty-text">{esc(text)}</div></div>',
        unsafe_allow_html=True,
    )


def render_report_header(title: str, stamp: str | None = None):
    c1, c2 = st.columns([0.82, 0.18])
    with c1:
        st.markdown(f'<div class="report-title"><span style="font-size:27px;color:#345AAB">♡</span>{esc(title)}</div>', unsafe_allow_html=True)
    if stamp:
        with c2:
            st.markdown(f'<div class="stamp-round">{esc(stamp)}</div>', unsafe_allow_html=True)
    st.markdown('<hr class="report-rule">', unsafe_allow_html=True)


def bmi_band(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Healthy range"
    if bmi < 30:
        return "Overweight"
    return "Obese range"


def insurance_insights(record: dict, charge: float, stats: dict | None) -> list[tuple]:
    cards = []
    if stats:
        diff = (charge / stats["avg"] - 1) * 100
        direction = "above" if diff >= 0 else "below"
        cards.append((
            "≈", "Compared with average",
            f"Your estimate is {abs(diff):.0f}% {direction} the dataset average of ${stats['avg']:,.0f}. The white marker shows the average.",
            charge / (stats["avg"] * 2) * 100, True,
        ))
    bmi = float(record["bmi"])
    cards.append((
        "◎", f"BMI {bmi:.1f}: {bmi_band(bmi)}",
        "The healthy BMI range is 18.5 to 24.9. BMI is one of the inputs the model compares between patients.",
        None, False,
    ))
    if str(record["smoker"]).lower() == "yes" and stats and stats.get("ratio"):
        cards.append((
            "!", "Smoking is the biggest factor",
            f"In this dataset smokers average ${stats['smoker_avg']:,.0f} a year, about {stats['ratio']:.1f}× the ${stats['non_avg']:,.0f} for non-smokers.",
            None, False,
        ))
    elif stats:
        cards.append((
            "✓", "Non-smoker group",
            f"Non-smokers in this dataset average ${stats['non_avg']:,.0f} a year, This is a dataset association, not a guaranteed charge.",
            None, False,
        ))
    else:
        cards.append((
            "i", "What drives the estimate",
            "Smoking status, BMI and age are usually the strongest signals in insurance charges.",
            None, False,
        ))
    return cards


LUNGS_SVG = (
    '<svg viewBox="0 0 120 120" fill="none" stroke="#fff" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M60 12v38"/><path d="M60 50c0 8-9 12-17 20"/><path d="M60 50c0 8 9 12 17 20"/>'
    '<path d="M50 38C36 38 23 62 21 88c-1 12 6 18 16 16 10-2 15-8 15-18V48c0-6 0-8-2-10Z" fill="#fff" fill-opacity=".14"/>'
    '<path d="M70 38c14 0 27 24 29 50 1 12-6 18-16 16-10-2-15-8-15-18V48c0-6 0-8 2-10Z" fill="#fff" fill-opacity=".14"/>'
    '<path d="M43 70c-6 6-10 14-11 24" stroke-opacity=".7"/><path d="M77 70c6 6 10 14 11 24" stroke-opacity=".7"/>'
    '<path d="M43 70c4 2 7 6 8 12" stroke-opacity=".7"/><path d="M77 70c-4 2-7 6-8 12" stroke-opacity=".7"/>'
    '</svg>'
)


def sidebar_art():
    st.markdown(f'<div class="lung-card">{LUNGS_SVG}</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Pages
# -----------------------------------------------------------------------------
def render_numerical():
    stats = insurance_stats()
    hero_stats = (
        [(f"{stats['records']:,}", "Patient records studied"),
         (f"${stats['avg']:,.0f}", "Average yearly charge"),
         (f"{stats['ratio']:.1f}×" if stats["ratio"] else "—", "Smoker vs non-smoker")]
        if stats else
        [("6", "Details needed"), (str(len(NUM_MODELS)), "Regression models"), ("Instant", "Result")]
    )
    render_hero(
        "Insurance estimator",
        "Estimate your insurance cost",
        "before you commit.",
        "Enter a few personal details. The saved regression model estimates charges using the same features as the training notebook.",
        hero_stats,
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(key="blue_insurance"):
            st.markdown('<div class="panel-heading"><span class="panel-icon">♡</span><div class="panel-title">Medical Insurance</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-subtitle">Predict Your Insurance Charges</div>', unsafe_allow_html=True)
            name = st.selectbox("Saved regression model", list(NUM_MODELS), key="num_choice",
                                on_change=clear_result, args=("insurance_result",))
            ready = model_status([NUM_MODELS[name], NUM_PREPROCESSOR])
            with st.form("insurance_prediction_form"):
                a, b = st.columns(2)
                age = a.number_input("Age", min_value=18, max_value=100, value=30, step=1)
                sex = b.selectbox("Sex", ["female", "male"], format_func=lambda x: x.title())
                c, d = st.columns(2)
                bmi = c.number_input("BMI", min_value=10.0, max_value=80.0, value=24.5, step=0.1, format="%.1f")
                children = d.number_input("Children", min_value=0, max_value=15, value=1, step=1)
                e, f = st.columns(2)
                smoker = e.selectbox("Smoker", ["no", "yes"], format_func=lambda x: "No" if x == "no" else "Yes")
                region = f.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"], format_func=str.title)
                submitted = st.form_submit_button("Predict Charges", use_container_width=True, disabled=not ready)

    with right:
        with st.container(key="paper_insurance"):
            render_report_header("Medical Report")
            if submitted:
                st.session_state.pop("insurance_result", None)
                record = pd.DataFrame([{
                    "age": age, "sex": sex, "bmi": bmi, "children": children,
                    "smoker": smoker, "region": region,
                }])
                try:
                    charge = predict_numerical(record, name)
                    st.session_state["insurance_result"] = {"record": record.iloc[0].to_dict(), "charge": charge, "model": name}
                except Exception as exc:
                    st.error(f"Prediction could not be completed: {exc}")
            result = st.session_state.get("insurance_result")
            if result and result.get("model") == name and ready:
                st.caption("Model: " + result["model"])
                labels = [("Age", result["record"]["age"]), ("Sex", str(result["record"]["sex"]).title()),
                          ("BMI", f'{result["record"]["bmi"]:.1f}'), ("Children", result["record"]["children"]),
                          ("Smoker", str(result["record"]["smoker"]).title()),
                          ("Region", str(result["record"]["region"]).title())]
                for key, value in labels:
                    st.markdown(f'<div class="report-row"><span class="report-key">{key}:</span><span class="report-value">{esc(value)}</span></div>', unsafe_allow_html=True)
                st.markdown('<hr class="report-rule">', unsafe_allow_html=True)
                st.markdown(f'<div class="result-box"><div class="result-label">Estimated Charges:</div><div class="result-value">$ {result["charge"]:,.2f}</div></div>', unsafe_allow_html=True)
                st.markdown('<div style="display:flex;justify-content:flex-end;margin-top:8px"><span class="stamp">PREDICTED</span></div>', unsafe_allow_html=True)
            else:
                render_empty("♡", "Your report will appear here", "Fill in the form and select Predict Charges to see your estimate.")

    result = st.session_state.get("insurance_result")
    if result and result.get("model") == name and ready:
        render_insights(insurance_insights(result["record"], result["charge"], stats))
    else:
        render_insights([
            ("1", "Enter your details", "Age, sex, BMI, children, smoking status and region are the six inputs the model uses.", None, False),
            ("2", "Saved regression model", "Feature engineering and the fitted preprocessor produce 11 features for the selected model.", None, False),
            ("3", "Read your report", "You get the estimate, how it compares with the average, and what is driving it.", None, False),
        ])


def render_images():
    render_hero(
        "Medical imaging",
        "Upload a scan,",
        "get a classification in seconds.",
        "The image is converted to grayscale and resized to match the format the model was trained on.",
        [(f"{sum(path.is_file() for path in IMG_MODELS.values())}/{len(IMG_MODELS)}", "Saved image model files"),
         ("PNG · JPG", "Accepted formats"),
         ("Grayscale", "Processing applied")],
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(key="blue_image"):
            st.markdown('<div class="panel-heading"><span class="panel-icon">▣</span><div class="panel-title">Medical File</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-subtitle">Upload Your Medical Image</div>', unsafe_allow_html=True)
            uploaded = st.file_uploader("Choose a medical image", type=["png", "jpg", "jpeg"], label_visibility="collapsed", key="medical_image_upload")
            st.markdown('<div class="small-muted" style="color:#F0F3FF;text-align:center">Supported formats: PNG, JPG, JPEG</div>', unsafe_allow_html=True)
            name = st.selectbox("Saved image model", list(IMG_MODELS), key="image_choice",
                                on_change=clear_result, args=("image_result",))
            model_path = IMG_MODELS[name]
            ready = model_status([model_path])
            if name == "K-Means Clustering":
                st.caption("Unsupervised clustering with a saved cluster-to-class mapping; no class probability.")
            else:
                st.caption("Uses the selected model's saved training preprocessing.")
            run = st.button("Analyze Image", use_container_width=True, disabled=not (uploaded and ready))
            image_id = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded else None
            old_result = st.session_state.get("image_result")
            if not old_result or old_result.get("image_id") != image_id or old_result.get("selection") != name:
                st.session_state.pop("image_result", None)

    with right:
        with st.container(key="paper_image"):
            st.markdown('<div class="report-title"><span style="font-size:27px;color:#345AAB">♡</span>Medical Image Report</div>', unsafe_allow_html=True)
            st.markdown('<hr class="report-rule">', unsafe_allow_html=True)
            if uploaded:
                try:
                    preview = Image.open(BytesIO(uploaded.getvalue()))
                    preview.load()
                    st.image(preview, use_container_width=True)
                except Exception as exc:
                    st.session_state.pop("image_result", None)
                    st.error(f"Invalid image file: {exc}")
                    return
                if run:
                    st.session_state.pop("image_result", None)
                    try:
                        with st.spinner("Running saved image model..."):
                            artifact = load_artifact(model_path)
                            _, label, confidence, cluster = predict_image(BytesIO(uploaded.getvalue()), artifact, name)
                        st.session_state["image_result"] = {
                            "label": label, "confidence": confidence, "image_id": image_id,
                            "model": str(artifact.get("model_name", name)), "selection": name,
                            "cluster": cluster,
                        }
                    except Exception as exc:
                        st.error(f"Image model could not process this file: {exc}")
                image_result = st.session_state.get("image_result")
                if image_result and ready and image_result.get("selection") == name:
                    st.markdown('<hr class="report-rule">', unsafe_allow_html=True)
                    st.caption("Model: " + image_result["model"])
                    conf = image_result["confidence"]
                    st.markdown('<div class="result-card"><div class="success-dot">✓</div><div style="flex:1"><div style="font-size:13px">Classification:</div>'
                                f'<div style="font-size:22px;color:#23975C;font-weight:900">{esc(image_result["label"])}</div>'
                                + (f'<div class="small-muted">Model probability: {conf:.1%}</div>'
                                   f'<div class="meter"><i style="width:{conf * 100:.0f}%"></i></div>' if conf is not None else '')
                                + '</div></div>', unsafe_allow_html=True)
                    if image_result.get("cluster") is not None:
                        st.caption(f'Assigned cluster: {image_result["cluster"]} · mapped class label (not a probability).')
                    elif conf is not None:
                        st.caption("Model probability, not clinical certainty.")
            else:
                render_empty("▣", "Your image and result will appear here", "Upload a chest X-ray on the left, then run the analysis.")

    render_insights([
        ("◎", "Use a clear image", "Use a frontal chest X-ray in PNG or JPEG format, not an arbitrary medical image.", None, False),
        ("▣", "What happens to your file", "It is converted to grayscale and resized to match the model's training format before prediction.", None, False),
        ("!", "Not a diagnosis", "The classification supports review only. A qualified clinician should confirm every finding.", None, False),
    ])


# Synthetic examples, not copied from the training or test dataset.
EXAMPLE_NOTES = {
    "Cardiology": (
        "CARDIOLOGY CONSULTATION: The patient has a history of coronary artery disease and hypertension. "
        "He reports exertional chest discomfort and shortness of breath. Electrocardiography shows ST-segment "
        "depression. Echocardiography demonstrates reduced left ventricular systolic function with an ejection "
        "fraction of 35%. Coronary angiography reveals stenosis of the left anterior descending artery. "
        "Cardiac catheterization findings were reviewed."
    ),
    "Radiology": (
        "MRI BRAIN WITHOUT CONTRAST: Axial T1, T2 and FLAIR sequences were obtained. "
        "The ventricles and sulci are normal in size and configuration. There is no evidence of acute "
        "intracranial hemorrhage, mass effect or midline shift. Diffusion-weighted images demonstrate no "
        "restricted diffusion. IMPRESSION: No acute intracranial abnormality."
    ),
    "Nephrology": (
        "NEPHROLOGY CONSULTATION: The patient has chronic kidney disease with progressive elevation of "
        "serum creatinine and blood urea nitrogen. Estimated glomerular filtration rate is reduced. "
        "Urinalysis demonstrates proteinuria. Renal ultrasound and serum electrolytes were reviewed. "
        "The assessment includes impaired renal function and evaluation for possible hemodialysis."
    ),
    "Orthopedic": (
        "ORTHOPEDIC EVALUATION: The patient reports persistent right knee pain following a twisting injury. "
        "Examination reveals medial joint line tenderness, effusion and limited range of motion. "
        "Lachman testing demonstrates anterior instability. MRI of the knee demonstrates a medial meniscus "
        "tear and anterior cruciate ligament injury. Orthopedic follow-up was recommended."
    ),
}


def set_example(text: str):
    st.session_state["text_query"] = text
    st.session_state.pop("text_result", None)


def render_text_ranking(response):
    kind = response["kind"]
    ranked = response["ranked"]
    st.markdown("**Top 3 predicted specialties**")
    if kind == "probability":
        for rank, (label, value) in enumerate(ranked[:3], 1):
            st.markdown(
                f'<div class="small-muted" style="margin-top:8px"><b>{rank}. {esc(label)}</b>'
                f'<span style="float:right">{value:.1%}</span></div>'
                f'<div class="meter" style="margin-top:4px"><i style="width:{value * 100:.2f}%"></i></div>',
                unsafe_allow_html=True,
            )
        remaining = max(0.0, 1.0 - sum(value for _, value in ranked[:3]))
        st.caption(f"Other specialties: {remaining:.1%} combined. Model probabilities, not clinical certainty.")
    else:
        st.dataframe(
            pd.DataFrame([(label, f"{value:.4f}") for label, value in ranked[:3]],
                         columns=["Specialty", "Decision score"]),
            hide_index=True, use_container_width=True,
        )
        st.caption("Linear SVM ranks classes by decision score. These scores are not percentages or probabilities.")
    with st.expander("All class scores"):
        title = "Probability" if kind == "probability" else "Decision score"
        rows = [(label, f"{value:.2%}" if kind == "probability" else f"{value:.4f}")
                for label, value in ranked]
        st.dataframe(pd.DataFrame(rows, columns=["Specialty", title]),
                     hide_index=True, use_container_width=True)


def render_text_comparison(response):
    results = response.get("comparison", {})
    errors = response.get("comparison_errors", {})
    if not results:
        return
    with st.expander("Compare models on this same note", expanded=True):
        rows = []
        for name in TEXT_MODELS:
            if name not in results:
                continue
            result = results[name]
            rows.append({
                "Model": name,
                "Predicted specialty": result["label"],
                "Probability": f'{result["confidence"]:.1%}' if result["confidence"] is not None else "Not available",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("All models use the same saved TF-IDF features. Probabilities are not directly comparable as measures of model accuracy.")
        for name, error in errors.items():
            st.warning(f"{name}: {error}")


def render_text():
    stats = text_stats()
    hero_stats = (
        [(f"{stats['records']:,}", "Cleaned dataset records"),
         (f"{stats['specialties']}", "Medical specialties"),
         ("TF-IDF", "Text model")]
        if stats else
        [("Text", "Input type"), ("Specialty", "Predicted output"), ("TF-IDF", "Text model")]
    )
    render_hero(
        "Clinical text",
        "Describe the case,",
        "see the likely specialty.",
        "Paste an English clinical transcription. The saved classifier predicts one of the specialties represented in the dataset.",
        hero_stats,
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(key="blue_text"):
            st.markdown('<div class="panel-heading"><span class="panel-icon">☏</span><div class="panel-title">Ask Our Medical AI</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-subtitle">Enter an English clinical note (not a medical chatbot)</div>', unsafe_allow_html=True)
            st.markdown('<div style="color:#F0F3FF;font-size:13px;font-weight:800;margin:8px 0 6px">Try a synthetic clinical note</div>', unsafe_allow_html=True)
            with st.container(key="chips"):
                cols = st.columns(len(EXAMPLE_NOTES))
                for col, (label, note) in zip(cols, EXAMPLE_NOTES.items()):
                    col.button(label, key=f"example_{label}", on_click=set_example, args=(note,), use_container_width=True)
            name = st.selectbox("Saved text classifier", list(TEXT_MODELS), key="text_choice",
                                on_change=clear_result, args=("text_result",))
            ready = model_status([TEXT_VECTORIZER, TEXT_MODELS[name]])
            with st.form("medical_text_form"):
                query = st.text_area("Medical text", key="text_query", placeholder="Enter a clinical note or medical transcription...", height=210, label_visibility="collapsed")
                submitted = st.form_submit_button("Classify Text", use_container_width=True, disabled=not ready)
            if submitted:
                st.session_state.pop("text_result", None)
                if not query.strip():
                    st.warning("Please enter medical text first.")
                else:
                    try:
                        with st.spinner("Running saved text classifiers..."):
                            features = prepare_text_features(query)
                            result = predict_text_features(features, name)
                            comparison, errors = compare_text_models(features, name, result)
                        st.session_state["text_result"] = {
                            **result, "query": query.strip(), "comparison": comparison,
                            "comparison_errors": errors,
                        }
                    except Exception as exc:
                        st.error(f"Text classification could not be completed: {exc}")

    with right:
        with st.container(key="paper_text"):
            response = st.session_state.get("text_result")
            valid_response = response and "ranked" in response and response.get("model") == name and response.get("query") == query.strip() and ready
            render_report_header("Medical Analysis Report", "ANALYZED" if valid_response else None)
            if valid_response:
                st.caption("Model: " + response["model"])
                st.markdown('<div style="font-family:Libre Baskerville,Georgia,serif;font-weight:800;margin:8px 0">Your Query:</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="query-pill">{esc(response["query"])}</div>', unsafe_allow_html=True)
                st.markdown('<hr class="report-rule">', unsafe_allow_html=True)
                st.markdown('<div style="font-family:Libre Baskerville,Georgia,serif;font-weight:800;margin:8px 0">Model Result:</div>', unsafe_allow_html=True)
                st.markdown(f'<div style="font-family:Libre Baskerville,Georgia,serif;font-weight:600;font-size:18px;line-height:1.65">Predicted medical specialty: <b>{esc(response["label"])}</b></div>', unsafe_allow_html=True)
                render_text_ranking(response)
                render_text_comparison(response)
            else:
                render_empty("☏", "Your analysis will appear here", "Write or pick an example note on the left, then select Classify Text to see the predicted specialty.")

    render_insights([
        ("✎", "Write it like a clinical note", "Include symptoms, findings and procedures. Longer, specific text gives the model more to work with.", None, False),
        ("◎", "How the result is produced", "The notebook’s text cleaning and saved TF-IDF vectorizer are applied before the selected classifier predicts.", None, False),
        ("!", "Not medical advice", "The predicted specialty is a suggestion for routing and review, not a diagnosis.", None, False),
    ])


def main():
    with st.sidebar:
        st.markdown('<div class="brand-mark">✿</div><div class="brand-name">Clinical Insight</div><div class="brand-sub">MEDICAL AI PLATFORM</div>', unsafe_allow_html=True)
        page = st.radio("Navigation", ["Insurance", "Medical File", "Medical AI"],
                        label_visibility="collapsed")
        sidebar_art()
        st.caption("Academic demonstration · Not for clinical use")

    if page == "Insurance":
        render_numerical()
    elif page == "Medical File":
        render_images()
    else:
        render_text()


if __name__ == "__main__":
    main()
