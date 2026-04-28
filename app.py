import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from bagging import BaggingClassifier
from config import CHURN_THRESHOLD, MODEL_PATH, PREPROCESS_CACHE_PATH
from evaluation import full_report, roc_curve_points
from preprocessing import encode_features


st.set_page_config(page_title="Churn Dashboard", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 18px;
}

h1, h2, h3 {
    letter-spacing: -0.02em;
}

.hero-card, .panel-card, .kpi-card {
    background: #0a0a0a;
    border: 1px solid #e7e5df;
    border-radius: 16px;
    box-shadow: 0 8px 18px rgba(0, 0, 0, 0.05);
}

.hero-card {
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
}

.hero-title {
    font-size: 2.1rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
}

.hero-subtitle {
    color: #4a4a4a;
    font-size: 1rem;
    line-height: 1.6;
}

.section-label {
    color: #616161;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.8rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
}

.kpi-card {
    padding: 1rem 1.05rem;
}

.kpi-title {
    color: #616161;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.3rem;
    font-weight: 700;
}

.kpi-value {
    color: #1f5aa6;
    font-size: 1.8rem;
    font-weight: 700;
}

.panel-card {
    padding: 1.05rem 1.15rem;
}

.stMetricLabel {
    font-size: 1rem !important;
}

.stMetricValue {
    font-size: 2rem !important;
}

/* Keep widget backgrounds default and text readable */
div[data-baseweb="input"],
div[data-baseweb="base-input"],
div[data-baseweb="select"] > div {
    background-color: var(--secondary-background-color) !important;
}

div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea,
div[data-baseweb="select"] input,
div[data-baseweb="select"] div,
div[data-baseweb="base-input"] input {
    color: var(--text-color) !important;
    -webkit-text-fill-color: var(--text-color) !important;
    caret-color: var(--text-color) !important;
}

/* Ensure selected dropdown value and dropdown options are visible */
div[data-baseweb="select"] span,
div[data-baseweb="select"] p,
ul[role="listbox"] li,
ul[role="listbox"] div {
    color: var(--text-color) !important;
}

div[data-baseweb="input"] input::placeholder,
div[data-baseweb="textarea"] textarea::placeholder {
    color: #808080 !important;
    opacity: 1 !important;
}

label,
.stMarkdown,
.stCaption {
    color: var(--text-color);
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path: str = MODEL_PATH) -> BaggingClassifier:
    return BaggingClassifier.load(path)


@st.cache_data
def load_results(path: str = "results.json") -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


@st.cache_data
def load_cached_arrays(path: str = PREPROCESS_CACHE_PATH):
    if not os.path.exists(path):
        return None
    cached = np.load(path, allow_pickle=True)
    return {
        "X_train": cached["X_train"],
        "X_test": cached["X_test"],
        "y_train": cached["y_train"],
        "y_test": cached["y_test"],
        "feature_names": cached["feature_names"].tolist(),
    }


def build_prediction_frame(feature_names: list[str], auto_total: bool) -> pd.DataFrame:
    """Build a full Telco-shaped row so the model receives the trained schema."""
    with st.form("predict_form"):
        left_col, middle_col, right_col = st.columns(3)

        with left_col:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])

        with middle_col:
            multiple = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
            internet = st.selectbox("Internet Service", ["No", "DSL", "Fiber optic"])
            online_security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
            online_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
            device_protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
            tech_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])

        with right_col:
            streaming_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
            streaming_movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0, step=0.5)

        total = monthly * tenure
        if not auto_total:
            total = st.number_input("Total Charges", min_value=0.0, value=float(total), step=1.0)

        submitted = st.form_submit_button("Predict Churn Risk")

    raw_row = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    df = pd.DataFrame([raw_row])
    df = encode_features(df)

    if df.isnull().sum().any():
        return df, False

    missing_features = [name for name in feature_names if name not in df.columns]
    if missing_features:
        return df, False

    return df[feature_names], submitted


st.title("Customer Churn Prediction")

results = load_results()
cache = load_cached_arrays()
model = load_model() if os.path.exists(MODEL_PATH) else None


overview_tab, predict_tab, perf_tab = st.tabs(["Overview", "Predict", "Model Performance"])

with overview_tab:
    st.subheader("Project Summary")
    st.markdown(
        """
<div class="panel-card">
  <div class="section-label">What this model does</div>
  <p style="margin:0; font-size:1.02rem; line-height:1.65; color:#2f2f2f;">
    This app uses a bagging ensemble of decision trees trained on the Telco churn dataset.
    Use the Predict tab to score one customer at a time and the Performance tab to inspect
    the ROC curve and confusion matrix.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.subheader("Insights")
    if results:
        insight_cols = st.columns(4)
        overview_metrics = [
            ("Trees", f"{results['n_trees']}", "Ensemble size"),
            ("Max Depth", f"{results['max_depth']}", "Tree complexity"),
            ("Train Churn", f"{results['churn_rate_train']:.1%}", "Training split"),
            ("Test Churn", f"{results['churn_rate_test']:.1%}", "Validation split"),
        ]
        for col, (label, value, note) in zip(insight_cols, overview_metrics):
            with col:
                st.markdown(
                    f"""
<div class="kpi-card">
  <div class="kpi-title">{label}</div>
  <div class="kpi-value">{value}</div>
  <div style="color:#6b6b6b; font-size:0.84rem; margin-top:0.3rem;">{note}</div>
</div>
""",
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        compare_df = pd.DataFrame(
            [
                ["Single Tree Accuracy", f"{results['single_tree']['accuracy']:.3f}"],
                ["Ensemble Accuracy", f"{results['ensemble']['accuracy']:.3f}"],
                ["Single Tree ROC AUC", f"{results['single_tree']['roc_auc']:.3f}"],
                ["Ensemble ROC AUC", f"{results['ensemble']['roc_auc']:.3f}"],
            ],
            columns=["Metric", "Value"],
        )
        st.dataframe(compare_df, use_container_width=True, hide_index=True)
    else:
        st.info("Run train.py to generate insights for this section.")

with predict_tab:
    if model is None or cache is None:
        st.info("Train the model first to enable predictions.")
    else:
        st.markdown(
            """
<div class="panel-card">
  <div class="section-label">Single-customer prediction</div>
  <p style="margin:0; font-size:1rem; line-height:1.6; color:#3a3a3a;">
    Use the inputs below to tweak the customer profile. More fields are available here
    so the prediction matches the Telco training schema.
  </p>
</div>
""",
            unsafe_allow_html=True,
        )

        threshold = st.slider(
            "Prediction Threshold",
            0.1,
            0.9,
            float(CHURN_THRESHOLD),
            0.05,
            help="Adjust the cutoff used to label churn vs no churn.",
        )
        auto_total = st.checkbox("Auto-calculate Total Charges from tenure and monthly charges", value=True)

        df_encoded, submitted = build_prediction_frame(cache["feature_names"], auto_total)
        if submitted:
            if df_encoded.isnull().sum().any():
                st.error("Some inputs could not be encoded. Please check selections.")
            else:
                X = df_encoded.values.astype(np.float64)
                proba = model.predict_proba(X)[0, 1]
                label = "Churn" if proba >= threshold else "No Churn"

                result_col_1, result_col_2 = st.columns(2)
                with result_col_1:
                    st.markdown(
                        f"""
<div class="panel-card">
  <div class="section-label">Prediction</div>
  <div style="font-size:1.35rem; font-weight:700; margin-top:0.15rem;">{label}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )
                with result_col_2:
                    st.markdown(
                        f"""
<div class="panel-card">
  <div class="section-label">Churn probability</div>
  <div style="font-size:1.35rem; font-weight:700; margin-top:0.15rem;">{proba:.2%}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )

                st.caption(f"Threshold: {threshold:.2f}")

with perf_tab:
    st.subheader("Model Performance")
    if model is None or cache is None:
        st.info("Train the model first to generate performance charts.")
    else:
        X_test = cache["X_test"]
        y_test = cache["y_test"]
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        report = full_report(
            y_test,
            y_pred,
            y_prob,
            oob_score=results["ensemble"].get("oob_score") if results else None,
        )

        chart_col, matrix_col = st.columns([3, 2])
        with chart_col:
            fpr, tpr, _ = roc_curve_points(y_test, y_prob[:, 1])
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            ax.plot(fpr, tpr, color="#1f5aa6", linewidth=3, label="ROC curve")
            ax.plot([0, 1], [0, 1], "--", color="#a8a8a8", label="Random")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve")
            ax.legend(loc="lower right")
            st.pyplot(fig, use_container_width=True)

        with matrix_col:
            cm = report["confusion_matrix"]
            cm_df = pd.DataFrame(
                [
                    {"Actual": "No Churn", "Pred No": cm["TN"], "Pred Yes": cm["FP"]},
                    {"Actual": "Churn", "Pred No": cm["FN"], "Pred Yes": cm["TP"]},
                ]
            )
            st.markdown(
                """
<div class="panel-card">
  <div class="section-label">Confusion matrix</div>
</div>
""",
                unsafe_allow_html=True,
            )
            st.dataframe(cm_df, use_container_width=True, hide_index=True)

        if results and "feature_importances" in results:
            st.markdown(
                """
<div class="panel-card">
  <div class="section-label">Feature importances</div>
</div>
""",
                unsafe_allow_html=True,
            )
            importance_df = pd.DataFrame(
                list(results["feature_importances"].items()),
                columns=["Feature", "Importance"],
            ).sort_values("Importance", ascending=False)
            st.bar_chart(importance_df.set_index("Feature"))
