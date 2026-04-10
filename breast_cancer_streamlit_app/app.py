import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Breast Cancer Prediction App", page_icon="🩺", layout="centered")

MODEL_PATH = Path("model.pkl")
METRICS_PATH = Path("metrics.txt")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("Breast Cancer Prediction App")
st.write(
    "เว็บแอปนี้ใช้โมเดล Machine Learning เพื่อทำนายผลเบื้องต้นว่า "
    "ก้อนเนื้อมีแนวโน้มเป็น **malignant** หรือ **benign** "
    "จากคุณลักษณะทางเซลล์วิทยา"
)

st.info("หมายเหตุ: ใช้เพื่อการศึกษาเท่านั้น ไม่ใช่การวินิจฉัยทางการแพทย์จริง")

if not MODEL_PATH.exists():
    st.error("ยังไม่พบไฟล์ model.pkl กรุณารัน train_model.py ก่อน")
    st.stop()

model = load_model()

st.subheader("กรอกค่าคุณลักษณะของตัวอย่าง")
st.caption("ค่าตัวอย่างด้านล่างเป็นค่ากลุ่มที่ใช้ใน dataset สาธารณะของ Wisconsin Breast Cancer")

col1, col2 = st.columns(2)

with col1:
    radius_mean = st.number_input("radius_mean", min_value=0.0, value=14.0, step=0.1)
    texture_mean = st.number_input("texture_mean", min_value=0.0, value=19.0, step=0.1)
    perimeter_mean = st.number_input("perimeter_mean", min_value=0.0, value=91.0, step=0.1)
    area_mean = st.number_input("area_mean", min_value=0.0, value=650.0, step=1.0)
    smoothness_mean = st.number_input("smoothness_mean", min_value=0.0, value=0.10, step=0.001, format="%.3f")
    compactness_mean = st.number_input("compactness_mean", min_value=0.0, value=0.10, step=0.001, format="%.3f")
    concavity_mean = st.number_input("concavity_mean", min_value=0.0, value=0.09, step=0.001, format="%.3f")
    concave_points_mean = st.number_input("concave points_mean", min_value=0.0, value=0.05, step=0.001, format="%.3f")
    symmetry_mean = st.number_input("symmetry_mean", min_value=0.0, value=0.18, step=0.001, format="%.3f")
    fractal_dimension_mean = st.number_input("fractal_dimension_mean", min_value=0.0, value=0.06, step=0.001, format="%.3f")

with col2:
    radius_se = st.number_input("radius_se", min_value=0.0, value=0.40, step=0.01)
    texture_se = st.number_input("texture_se", min_value=0.0, value=1.20, step=0.01)
    perimeter_se = st.number_input("perimeter_se", min_value=0.0, value=2.80, step=0.01)
    area_se = st.number_input("area_se", min_value=0.0, value=40.0, step=0.1)
    smoothness_se = st.number_input("smoothness_se", min_value=0.0, value=0.007, step=0.001, format="%.3f")
    compactness_se = st.number_input("compactness_se", min_value=0.0, value=0.025, step=0.001, format="%.3f")
    concavity_se = st.number_input("concavity_se", min_value=0.0, value=0.030, step=0.001, format="%.3f")
    concave_points_se = st.number_input("concave points_se", min_value=0.0, value=0.012, step=0.001, format="%.3f")
    symmetry_se = st.number_input("symmetry_se", min_value=0.0, value=0.020, step=0.001, format="%.3f")
    fractal_dimension_se = st.number_input("fractal_dimension_se", min_value=0.0, value=0.003, step=0.001, format="%.3f")

st.subheader("Worst features")
col3, col4 = st.columns(2)

with col3:
    radius_worst = st.number_input("radius_worst", min_value=0.0, value=16.5, step=0.1)
    texture_worst = st.number_input("texture_worst", min_value=0.0, value=25.0, step=0.1)
    perimeter_worst = st.number_input("perimeter_worst", min_value=0.0, value=108.0, step=0.1)
    area_worst = st.number_input("area_worst", min_value=0.0, value=850.0, step=1.0)
    smoothness_worst = st.number_input("smoothness_worst", min_value=0.0, value=0.14, step=0.001, format="%.3f")

with col4:
    compactness_worst = st.number_input("compactness_worst", min_value=0.0, value=0.25, step=0.001, format="%.3f")
    concavity_worst = st.number_input("concavity_worst", min_value=0.0, value=0.30, step=0.001, format="%.3f")
    concave_points_worst = st.number_input("concave points_worst", min_value=0.0, value=0.12, step=0.001, format="%.3f")
    symmetry_worst = st.number_input("symmetry_worst", min_value=0.0, value=0.28, step=0.001, format="%.3f")
    fractal_dimension_worst = st.number_input("fractal_dimension_worst", min_value=0.0, value=0.08, step=0.001, format="%.3f")

input_df = pd.DataFrame([{
    "mean radius": radius_mean,
    "mean texture": texture_mean,
    "mean perimeter": perimeter_mean,
    "mean area": area_mean,
    "mean smoothness": smoothness_mean,
    "mean compactness": compactness_mean,
    "mean concavity": concavity_mean,
    "mean concave points": concave_points_mean,
    "mean symmetry": symmetry_mean,
    "mean fractal dimension": fractal_dimension_mean,
    "radius error": radius_se,
    "texture error": texture_se,
    "perimeter error": perimeter_se,
    "area error": area_se,
    "smoothness error": smoothness_se,
    "compactness error": compactness_se,
    "concavity error": concavity_se,
    "concave points error": concave_points_se,
    "symmetry error": symmetry_se,
    "fractal dimension error": fractal_dimension_se,
    "worst radius": radius_worst,
    "worst texture": texture_worst,
    "worst perimeter": perimeter_worst,
    "worst area": area_worst,
    "worst smoothness": smoothness_worst,
    "worst compactness": compactness_worst,
    "worst concavity": concavity_worst,
    "worst concave points": concave_points_worst,
    "worst symmetry": symmetry_worst,
    "worst fractal dimension": fractal_dimension_worst
}])

with st.expander("ดูข้อมูลที่กรอก"):
    st.dataframe(input_df)

if st.button("Predict"):
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    st.subheader("Prediction Result")
    if pred == 0:
        st.error(f"ผลทำนาย: Malignant (มีแนวโน้มร้าย) | Probability = {proba[0]:.2%}")
    else:
        st.success(f"ผลทำนาย: Benign (มีแนวโน้มไม่ร้าย) | Probability = {proba[1]:.2%}")

if METRICS_PATH.exists():
    st.subheader("Model Performance")
    st.code(METRICS_PATH.read_text(encoding="utf-8"))
