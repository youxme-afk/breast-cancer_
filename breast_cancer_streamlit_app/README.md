# Breast Cancer Prediction App with Streamlit

โปรเจกต์นี้เป็นตัวอย่าง Machine Learning application ด้วย Streamlit สำหรับใช้ส่งงานวิชา โดยใช้ **Breast Cancer Wisconsin Diagnostic Dataset** ซึ่งเป็นชุดข้อมูลสาธารณะจาก UCI และเข้าถึงได้ผ่าน `scikit-learn`.

## Features
- ฝึกโมเดล Random Forest สำหรับงาน classification
- แสดงผลทำนายผ่าน Streamlit web app
- แสดงผลลัพธ์ model performance
- พร้อม deploy บน Streamlit Community Cloud

## Dataset
- Public dataset: Breast Cancer Wisconsin (Diagnostic)
- UCI source: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Loaded in code via `sklearn.datasets.load_breast_cancer`

## Project structure
```text
breast_cancer_streamlit_app/
├─ app.py
├─ train_model.py
├─ breast_cancer_data.csv
├─ model.pkl
├─ metrics.txt
├─ requirements.txt
└─ README.md
```

## Run locally
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Create a new GitHub repository
2. Upload all project files
3. Go to https://share.streamlit.io/ or Streamlit Community Cloud
4. Choose your GitHub repository
5. Set the main file path to `app.py`
6. Deploy

## Suggested repository name
`breast-cancer-streamlit-app`

## Suggested app title
`Breast Cancer Prediction App`

## Important note
This app is for educational purposes only and is not intended for real medical diagnosis.
