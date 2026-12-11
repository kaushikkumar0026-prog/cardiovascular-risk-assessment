# 🫀 Cardiovascular Risk Assessment

An interactive clinical screening web application that estimates coronary heart disease risk from routine patient vitals, symptom history, and non-invasive cardiac diagnostics.

🔗 **Live Web App:** [heart-risk-predictor-k7pt.onrender.com](https://heart-risk-predictor-k7pt.onrender.com)  
*(Note: Hosted on Render's free tier—if the instance has been idle, the initial load may take 30–50 seconds while the server wakes up.)*

---

## ✨ Key Features

- **Real-Time Risk Stratification:** Computes cardiovascular risk probability and categorizes results into **Low**, **Moderate**, or **Elevated** risk tiers with visual confidence indicators.
- **Quick Clinical Presets:** Built-in sidebar profiles (**Custom Input**, **Healthy Baseline**, and **Elevated Clinical Profile**) to demonstrate how different biomarker combinations shift model predictions.
- **Automated Risk-Driver Analysis:** Evaluates patient metrics against standard clinical thresholds—including age-adjusted maximum heart rate (`220 - age`), resting blood pressure, serum cholesterol, and fasting blood sugar—to flag elevated risk factors and highlight healthy baselines.
- **Diagnostic Reference Guide:** Plain-English explanations and visual benchmarks for specialized cardiac parameters such as chest pain classification, ST depression (`Oldpeak`), fluoroscopy major vessel counts, and thalassemia perfusion scans.

---

## 🧠 Model & Data Pipeline

- **Dataset:** UCI Heart Disease (Cleveland) dataset (`297` validated patient records across `13` clinical and demographic features).
- **Preprocessing:** Feature standardization using `StandardScaler` fit strictly on the training split to prevent data leakage, with scaler parameters bundled alongside model weights for consistent inference.
- **Neural Network Architecture:** Multi-layer perceptron (`13 → 32 → 16 → 1`) built in PyTorch with `ReLU` activations, `Dropout(0.2)` regularization, and `BCEWithLogitsLoss`.
- **Frontend & Deployment:** Interactive multi-tab dashboard built with Streamlit and deployed via GitHub auto-deploy on Render.

---

## 📂 Project Structure

```text
heart-risk-predictor/
├── .streamlit/
│   └── config.toml        # Custom clinical UI theme configuration
├── app.py                 # Streamlit web application & inference dashboard
├── train.py               # Data preprocessing, model training & serialization script
├── heart_model.pth        # Saved PyTorch model state_dict and fitted scaler
├── requirements.txt       # CPU-optimized Python dependencies
└── README.md              # Project documentation
