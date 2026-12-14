from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.utils.validation import check_is_fitted
import streamlit as st

st.set_page_config(
    page_title="MedVision — Multi-Modal Clinical AI",
    page_icon="🩺",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
NUM_DIR = BASE_DIR / "part_a_numerical"
IMG_DIR = BASE_DIR / "part_b_images"
TXT_DIR = BASE_DIR / "part_c_text"

NUMERICAL_CSV_CANDIDATES = [
    NUM_DIR / "insurance.csv",
    BASE_DIR / "insurance.csv",
]
TEXT_CLEANED_CANDIDATES = [
    TXT_DIR / "data" / "medical_text_cleaned.csv",
    BASE_DIR / "data" / "medical_text_cleaned.csv",
]

IMAGE_CLASS_NAMES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
IMG_SIZE = (128, 128)


def find_existing_path(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None


def find_models_in_folder(folder: Path):
    if not folder.exists():
        return []
    models = []
    for ext in ("*.joblib", "*.pkl"):
        models.extend(folder.rglob(ext))
    return sorted(models)


@st.cache_resource
def load_fitted_artifact(model_path: Path):
    artifact = joblib.load(model_path)
    check_is_fitted(artifact)
    return artifact


@st.cache_resource
def train_fallback_numerical_model(csv_path: Path):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    df_num = pd.read_csv(csv_path).dropna()
    target_col = "charges" if "charges" in df_num.columns else df_num.columns[-1]
    X = df_num.drop(columns=[target_col])
    y = df_num[target_col]

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("model", RandomForestRegressor(n_estimators=150, random_state=42)),
        ]
    )
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe.fit(X_train, y_train)
    return pipe


@st.cache_resource
def train_fallback_text_model(csv_path: Path):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    df_txt = pd.read_csv(csv_path).dropna(subset=["transcription", "medical_specialty"])
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipe.fit(df_txt["transcription"].astype(str), df_txt["medical_specialty"].astype(str))
    return pipe, df_txt


def preprocess_xray_image(uploaded_file, per_image_norm: bool = False) -> np.ndarray:
    img = Image.open(uploaded_file).convert("L").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if per_image_norm:
        mean = arr.mean()
        std = arr.std()
        if std > 1e-8:
            arr = (arr - mean) / std
    return arr.reshape(1, -1)


def render_overview():
    st.title("MedVision — Multi-Modal Medical AI")
    st.caption("Integrated care support for insurance estimation, chest X-ray screening, and clinical notes.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Insurance Cost Estimation")
        st.write("Estimate expected medical coverage charges based on patient details, BMI, and smoking status.")
    with c2:
        st.subheader("Chest X-Ray Screening")
        st.write("Upload a chest radiograph to review screening results across respiratory findings.")
    with c3:
        st.subheader("Clinical Notes")
        st.write("Review and classify clinical transcriptions by medical specialty.")


def render_numerical(num_models, num_csv_path):
    st.header("Numerical Pipeline — Medical Insurance")

    use_saved = False
    selected_model_path = None
    if num_models:
        option = st.selectbox(
            "Numerical Model Source",
            ["Auto Fallback (insurance.csv)"] + [str(m.relative_to(BASE_DIR)) for m in num_models],
        )
        if option != "Auto Fallback (insurance.csv)":
            use_saved = True
            selected_model_path = BASE_DIR / option

    model = None
    if use_saved and selected_model_path is not None:
        try:
            model = load_fitted_artifact(selected_model_path)
            st.caption(f"Using saved fitted model: `{selected_model_path.relative_to(BASE_DIR)}`")
        except Exception as exc:
            st.error(f"Saved numerical model failed validation (`{selected_model_path.name}`): {exc}")
            if num_csv_path is not None:
                model = train_fallback_numerical_model(num_csv_path)
                st.info("Switched automatically to fitted fallback model trained on `insurance.csv`.")
    elif num_csv_path is not None:
        model = train_fallback_numerical_model(num_csv_path)
        st.caption(f"Using fitted fallback model trained on `{num_csv_path.relative_to(BASE_DIR)}`.")
    else:
        st.warning("No saved numerical model or `insurance.csv` found in `part_a_numerical`.")

    mode = st.radio("Input Mode", ["Single Record Form", "Upload CSV"], horizontal=True)

    if mode == "Single Record Form":
        with st.form("numerical_form"):
            c1, c2, c3 = st.columns(3)
            age = c1.number_input("Age", min_value=0, max_value=120, value=35)
            bmi = c2.number_input("BMI", min_value=10.0, max_value=70.0, value=24.5, step=0.1)
            children = c3.number_input("Children / Dependents", min_value=0, max_value=15, value=0)

            c4, c5, c6 = st.columns(3)
            sex = c4.selectbox("Sex", ["female", "male"])
            smoker = c5.selectbox("Smoker", ["no", "yes"])
            region = c6.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

            submitted = st.form_submit_button("Run Numerical Prediction")

        if submitted:
            input_df = pd.DataFrame(
                [{"age": age, "bmi": bmi, "children": children, "sex": sex, "smoker": smoker, "region": region}]
            )
            st.dataframe(input_df, use_container_width=True)
            if model is not None:
                try:
                    pred = float(model.predict(input_df)[0])
                    st.success(f"Estimated Insurance Charges: **${pred:,.2f}**")
                except Exception as exc:
                    st.error(f"Prediction error: {exc}")
    else:
        csv_file = st.file_uploader("Upload numerical CSV", type=["csv"])
        if csv_file is not None:
            df_in = pd.read_csv(csv_file)
            st.dataframe(df_in.head(20), use_container_width=True)
            if model is not None and st.button("Predict Batch"):
                try:
                    preds = model.predict(df_in)
                    out_df = df_in.copy()
                    out_df["predicted_charges"] = preds
                    st.dataframe(out_df.head(50), use_container_width=True)
                except Exception as exc:
                    st.error(f"Batch prediction error: {exc}")


def render_images(img_models):
    st.header("Images Pipeline — Chest X-Ray Classification")

    selected_model_path = None
    if img_models:
        chosen = st.selectbox(
            "Select Saved Image Model (`part_b_images`)",
            [str(m.relative_to(BASE_DIR)) for m in img_models],
        )
        selected_model_path = BASE_DIR / chosen

    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        uploaded_img = st.file_uploader("Upload Chest X-Ray Image", type=["png", "jpg", "jpeg"])
        per_img_norm = st.checkbox("Apply per-image normalization (mean/std)", value=False)

        if uploaded_img is not None:
            st.image(uploaded_img, caption="Uploaded X-Ray", use_container_width=True)
            feat_vec = preprocess_xray_image(uploaded_img, per_image_norm=per_img_norm)
            st.caption(f"Preprocessed feature vector shape: `{feat_vec.shape}` (128x128 grayscale flattened)")

            if selected_model_path is not None:
                try:
                    model = load_fitted_artifact(selected_model_path)
                    pred = model.predict(feat_vec)[0]
                    label = (
                        IMAGE_CLASS_NAMES[int(pred)]
                        if isinstance(pred, (int, np.integer)) and int(pred) < len(IMAGE_CLASS_NAMES)
                        else str(pred)
                    )
                    st.success(f"Predicted Class: **{label}**")
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(feat_vec)[0]
                        prob_df = pd.DataFrame({"Class": IMAGE_CLASS_NAMES[: len(probs)], "Probability": probs})
                        st.dataframe(prob_df, use_container_width=True)
                except Exception as exc:
                    st.error(f"Could not run saved image model: {exc}")
            else:
                st.info("No saved model found in `part_b_images` yet. Save your fitted ensemble/model there to run live X-Ray predictions.")

    with col_right:
        st.subheader("Ensemble & Baselines Summary (Validation)")
        summary_df = pd.DataFrame(
            [
                {"Model": "Stacking (5 models)", "Type": "Stacking", "CV Acc": np.nan, "Train Acc": 0.9994, "Val Acc": 0.7997},
                {"Model": "Soft Voting (5 models)", "Type": "Voting", "CV Acc": np.nan, "Train Acc": 1.0000, "Val Acc": 0.7872},
                {"Model": "Gradient Boosting", "Type": "Boosting", "CV Acc": 0.7633, "Train Acc": 0.9735, "Val Acc": 0.7705},
                {"Model": "Logistic Regression (RBF)", "Type": "Single (RBF)", "CV Acc": 0.7668, "Train Acc": 0.8873, "Val Acc": 0.7677},
                {"Model": "Extra Trees", "Type": "Bagging", "CV Acc": 0.7576, "Train Acc": 1.0000, "Val Acc": 0.7510},
                {"Model": "Random Forest", "Type": "Bagging", "CV Acc": 0.7457, "Train Acc": 1.0000, "Val Acc": 0.7427},
                {"Model": "KNN", "Type": "Single", "CV Acc": 0.7442, "Train Acc": 1.0000, "Val Acc": 0.7330},
                {"Model": "Logistic Regression", "Type": "Single", "CV Acc": 0.7296, "Train Acc": 0.7677, "Val Acc": 0.7149},
            ]
        )
        st.dataframe(summary_df, use_container_width=True)

        test_df = pd.DataFrame(
            [
                {"Class": "COVID", "Precision": 0.74, "Recall": 0.77, "F1-Score": 0.76, "Support": 180},
                {"Class": "Lung_Opacity", "Precision": 0.78, "Recall": 0.74, "F1-Score": 0.76, "Support": 179},
                {"Class": "Normal", "Precision": 0.74, "Recall": 0.73, "F1-Score": 0.73, "Support": 180},
                {"Class": "Viral Pneumonia", "Precision": 0.93, "Recall": 0.96, "F1-Score": 0.95, "Support": 180},
            ]
        )
        st.caption("Final Test Evaluation (Stacking on raw pixels, Overall Accuracy = 0.80, n = 719)")
        st.dataframe(test_df, use_container_width=True)


def render_text(txt_models, text_csv_path):
    st.header("Text Pipeline — Medical Specialty Classification")

    if text_csv_path is None:
        st.warning("`medical_text_cleaned.csv` was not found in `part_c_text/data`.")
        return

    df_txt = pd.read_csv(text_csv_path).dropna(subset=["transcription", "medical_specialty"])

    selected_model_path = None
    if txt_models:
        choice = st.selectbox(
            "Text Model Source",
            ["Fallback TF-IDF + LogisticRegression"] + [str(m.relative_to(BASE_DIR)) for m in txt_models],
        )
        if choice != "Fallback TF-IDF + LogisticRegression":
            selected_model_path = BASE_DIR / choice

    if selected_model_path is not None:
        try:
            model = load_fitted_artifact(selected_model_path)
            st.caption(f"Using saved fitted model: `{selected_model_path.relative_to(BASE_DIR)}`")
        except Exception as exc:
            st.error(f"Saved text model failed validation: {exc}")
            model, _ = train_fallback_text_model(text_csv_path)
    else:
        model, _ = train_fallback_text_model(text_csv_path)
        st.caption("Using cached TF-IDF + LogisticRegression fallback trained on `medical_text_cleaned.csv`.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Cleaned Records", len(df_txt))
    c2.metric("Medical Specialties", df_txt["medical_specialty"].nunique())
    c3.metric("Unique Transcriptions", df_txt["transcription"].nunique())

    st.subheader("Specialty Distribution")
    st.bar_chart(df_txt["medical_specialty"].value_counts())

    st.subheader("Try Clinical Note Classification")
    sample_note = st.text_area(
        "Enter medical transcription text",
        height=150,
        placeholder="Paste a clinical note or procedure description...",
    )
    if st.button("Classify Medical Text"):
        if not sample_note.strip():
            st.warning("Please enter some text first.")
        else:
            pred_specialty = model.predict([sample_note])[0]
            st.success(f"Predicted Specialty: **{pred_specialty}**")
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([sample_note])[0]
                top_idx = np.argsort(probs)[::-1][:5]
                top_df = pd.DataFrame(
                    {
                        "Specialty": model.classes_[top_idx],
                        "Probability": np.round(probs[top_idx], 4),
                    }
                )
                st.dataframe(top_df, use_container_width=True)


def main():
    num_models = find_models_in_folder(NUM_DIR)
    img_models = find_models_in_folder(IMG_DIR)
    txt_models = find_models_in_folder(TXT_DIR)

    num_csv_path = find_existing_path(NUMERICAL_CSV_CANDIDATES)
    text_csv_path = find_existing_path(TEXT_CLEANED_CANDIDATES)

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Overview", "Numerical", "Images", "Text"])

    if page == "Overview":
        render_overview()
    elif page == "Numerical":
        render_numerical(num_models, num_csv_path)
    elif page == "Images":
        render_images(img_models)
    elif page == "Text":
        render_text(txt_models, text_csv_path)


if __name__ == "__main__":
    main()