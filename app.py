"""Streamlit demonstration for a synthetic student-score regression model."""
import joblib
import streamlit as st

from model import MODEL_PATH, predict, train

st.set_page_config(page_title="Student Performance Analyzer", page_icon="🎓", layout="centered")


@st.cache_resource
def get_model():
    # A fresh clone works without a committed pickle. Only load a model you
    # produced locally using train_model.py; Joblib is not a safe file format
    # for untrusted artifacts.
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    model, _ = train()
    return model


st.markdown("###### MACHINE LEARNING · DEMONSTRATION")
st.title("Student Performance Analyzer")
st.write("Explore how academic and lifestyle inputs affect a Random Forest model's estimated final score.")
st.info("Educational demo trained on synthetic data. Not validated for real students; do not use for grading, admissions, or other consequential decisions.")

with st.form("performance"):
    st.subheader("Student inputs")
    left, right = st.columns(2)
    with left:
        study_hours = st.slider("Daily study hours", 0.5, 10.0, 4.0, 0.5)
        attendance = st.slider("Attendance (%)", 50.0, 100.0, 80.0, 1.0)
        previous_score = st.slider("Previous exam score", 35.0, 95.0, 65.0, 1.0)
    with right:
        assignments = st.slider("Assignments completed (%)", 30, 100, 75, 1)
        sleep_hours = st.slider("Sleep hours per night", 4.0, 9.0, 7.0, 0.5)
    submitted = st.form_submit_button("Predict performance", type="primary", use_container_width=True)

if submitted:
    score, category = predict(get_model(), [study_hours, attendance, previous_score, assignments, sleep_hours])
    st.subheader("Model estimate")
    score_col, category_col = st.columns(2)
    score_col.metric("Estimated final score", f"{score:.1f} / 100")
    category_col.metric("Illustrative category", category)
    st.progress(score / 100)
    st.caption("Categories are fixed thresholds, not a second classification model.")

with st.expander("How it works"):
    st.write("Five numeric inputs feed a Random Forest Regressor with 150 trees. A deterministic 80/20 split is used to assess the model on synthetic held-out data. The category is calculated from the score: Excellent ≥85, Good ≥70, Average ≥50, otherwise Needs Improvement.")
