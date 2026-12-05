import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(
    page_title="Cardiovascular Risk Assessment",
    page_icon="🫀",
    layout="wide",
)


class HeartRiskNet(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def load_artifacts():
    checkpoint = torch.load(
        "heart_model.pth",
        map_location=torch.device("cpu"),
        weights_only=False,
    )
    model = HeartRiskNet(len(checkpoint["feature_names"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["scaler"]


model, scaler = load_artifacts()

PRESETS = {
    "Custom Input": {
        "age": 52,
        "sex": "Male",
        "trestbps": 125,
        "chol": 220,
        "fbs": "No",
        "thalach": 155,
        "cp": "Non-Anginal Pain",
        "exang": "No",
        "oldpeak": 1.0,
        "restecg": "Normal",
        "slope": "Upsloping",
        "ca": 0,
        "thal": "Normal",
    },
    "Healthy Baseline (Low Risk)": {
        "age": 38,
        "sex": "Female",
        "trestbps": 112,
        "chol": 178,
        "fbs": "No",
        "thalach": 176,
        "cp": "Typical Angina",
        "exang": "No",
        "oldpeak": 0.2,
        "restecg": "Normal",
        "slope": "Upsloping",
        "ca": 0,
        "thal": "Normal",
    },
    "Elevated Clinical Profile (High Risk)": {
        "age": 63,
        "sex": "Male",
        "trestbps": 154,
        "chol": 286,
        "fbs": "Yes",
        "thalach": 118,
        "cp": "Asymptomatic",
        "exang": "Yes",
        "oldpeak": 2.8,
        "restecg": "Left Ventricular Hypertrophy",
        "slope": "Flat",
        "ca": 2,
        "thal": "Reversible Defect",
    },
}

with st.sidebar:
    st.header("Quick Demo Profiles")
    st.caption("Load a sample patient profile to test how clinical markers shift the risk assessment.")
    selected_preset = st.selectbox("Select Patient Profile", list(PRESETS.keys()))
    defaults = PRESETS[selected_preset]

    st.divider()
    st.subheader("Risk Tier Thresholds")
    st.markdown(
        "- **Low Risk:** `< 35%`\n"
        "- **Moderate Risk:** `35% – 64%`\n"
        "- **Elevated Risk:** `≥ 65%`"
    )
    st.divider()
    st.caption(
        "Disclaimer: Built for educational and portfolio demonstration purposes. "
        "Always consult a licensed physician for clinical evaluation."
    )

st.title("🫀 Cardiovascular Risk Assessment")
st.markdown(
    "Interactive clinical screening dashboard that estimates coronary risk from "
    "routine vitals, symptom history, and non-invasive cardiac diagnostics."
)

left_col, right_col = st.columns([1.05, 1.15], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("1. Demographics & Routine Vitals")
        v1, v2 = st.columns(2)
        with v1:
            age = st.slider("Age (years)", 25, 85, defaults["age"], key=f"age_{selected_preset}")
            trestbps = st.slider(
                "Resting Blood Pressure (mm Hg)",
                90,
                200,
                defaults["trestbps"],
                help="Normal resting systolic BP is typically below 120 mm Hg.",
                key=f"bp_{selected_preset}",
            )
            fbs_options = ["No", "Yes"]
            fbs_label = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                fbs_options,
                index=fbs_options.index(defaults["fbs"]),
                help="Elevated fasting glucose is a primary metabolic risk factor.",
                key=f"fbs_{selected_preset}",
            )
        with v2:
            sex_options = ["Male", "Female"]
            sex_label = st.selectbox(
                "Biological Sex",
                sex_options,
                index=sex_options.index(defaults["sex"]),
                key=f"sex_{selected_preset}",
            )
            chol = st.slider(
                "Serum Cholesterol (mg/dl)",
                120,
                560,
                defaults["chol"],
                help="Desirable total cholesterol is generally under 200 mg/dl.",
                key=f"chol_{selected_preset}",
            )
            thalach = st.slider(
                "Max Heart Rate Achieved (bpm)",
                70,
                210,
                defaults["thalach"],
                help="Peak heart rate recorded during exercise stress testing.",
                key=f"hr_{selected_preset}",
            )

    with st.container(border=True):
        st.subheader("2. Symptoms & Diagnostic Tests")
        d1, d2 = st.columns(2)
        with d1:
            cp_options = [
                "Typical Angina",
                "Atypical Angina",
                "Non-Anginal Pain",
                "Asymptomatic",
            ]
            cp_label = st.selectbox(
                "Chest Pain Presentation",
                cp_options,
                index=cp_options.index(defaults["cp"]),
                key=f"cp_{selected_preset}",
            )
            restecg_options = [
                "Normal",
                "ST-T Wave Abnormality",
                "Left Ventricular Hypertrophy",
            ]
            restecg_label = st.selectbox(
                "Resting ECG Result",
                restecg_options,
                index=restecg_options.index(defaults["restecg"]),
                key=f"ecg_{selected_preset}",
            )
            ca_options = [0, 1, 2, 3]
            ca = st.selectbox(
                "Major Vessels Colored (Fluoroscopy)",
                ca_options,
                index=ca_options.index(defaults["ca"]),
                help="Number of major coronary vessels (0–3) showing narrowing on fluoroscopy.",
                key=f"ca_{selected_preset}",
            )
        with d2:
            exang_options = ["No", "Yes"]
            exang_label = st.selectbox(
                "Exercise-Induced Angina",
                exang_options,
                index=exang_options.index(defaults["exang"]),
                help="Chest discomfort triggered during physical exertion.",
                key=f"exang_{selected_preset}",
            )
            oldpeak = st.slider(
                "Exercise ST Depression (Oldpeak)",
                0.0,
                6.2,
                defaults["oldpeak"],
                step=0.1,
                help="ST-segment depression induced by exercise relative to rest (in mm).",
                key=f"oldpeak_{selected_preset}",
            )
            slope_options = ["Upsloping", "Flat", "Downsloping"]
            slope_label = st.selectbox(
                "Peak Exercise ST Slope",
                slope_options,
                index=slope_options.index(defaults["slope"]),
                key=f"slope_{selected_preset}",
            )

        thal_options = ["Normal", "Fixed Defect", "Reversible Defect"]
        thal_label = st.selectbox(
            "Thalassemia Myocardial Scan",
            thal_options,
            index=thal_options.index(defaults["thal"]),
            help="Nuclear stress test indicator of blood flow to heart muscle.",
            key=f"thal_{selected_preset}",
        )

sex = 1 if sex_label == "Male" else 0
fbs = 1 if fbs_label == "Yes" else 0
exang = 1 if exang_label == "Yes" else 0

cp_map = {
    "Typical Angina": 1,
    "Atypical Angina": 2,
    "Non-Anginal Pain": 3,
    "Asymptomatic": 4,
}
restecg_map = {
    "Normal": 0,
    "ST-T Wave Abnormality": 1,
    "Left Ventricular Hypertrophy": 2,
}
slope_map = {
    "Upsloping": 1,
    "Flat": 2,
    "Downsloping": 3,
}
thal_map = {
    "Normal": 3,
    "Fixed Defect": 6,
    "Reversible Defect": 7,
}

features = np.array(
    [[
        age,
        sex,
        cp_map[cp_label],
        trestbps,
        chol,
        fbs,
        restecg_map[restecg_label],
        thalach,
        exang,
        oldpeak,
        slope_map[slope_label],
        ca,
        thal_map[thal_label],
    ]],
    dtype=np.float32,
)

scaled_features = scaler.transform(features)
input_tensor = torch.tensor(scaled_features, dtype=torch.float32)

with torch.no_grad():
    logit = model(input_tensor)
    probability = torch.sigmoid(logit).item()

risk_pct = probability * 100
estimated_max_hr = 220 - age

risk_flags = []
favorable_flags = []

if trestbps >= 130:
    risk_flags.append(f"Elevated resting blood pressure ({trestbps} mm Hg)")
elif trestbps < 120:
    favorable_flags.append(f"Optimal resting blood pressure ({trestbps} mm Hg)")

if chol >= 240:
    risk_flags.append(f"High serum cholesterol ({chol} mg/dl)")
elif chol < 200:
    favorable_flags.append(f"Desirable cholesterol level ({chol} mg/dl)")

if fbs == 1:
    risk_flags.append("Elevated fasting blood sugar (> 120 mg/dl)")

if exang == 1:
    risk_flags.append("Exercise-induced angina present")
else:
    favorable_flags.append("No exercise-induced angina")

if oldpeak >= 1.5:
    risk_flags.append(f"Notable exercise ST depression ({oldpeak:.1f} mm)")
elif oldpeak <= 0.5:
    favorable_flags.append(f"Minimal ST depression ({oldpeak:.1f} mm)")

if ca >= 1:
    risk_flags.append(f"{ca} major vessel(s) flagged on fluoroscopy")
else:
    favorable_flags.append("0 narrowed vessels on fluoroscopy")

if thal_label != "Normal":
    risk_flags.append(f"Thalassemia scan shows {thal_label.lower()}")
else:
    favorable_flags.append("Normal thalassemia perfusion scan")

if cp_label == "Asymptomatic":
    risk_flags.append("Asymptomatic chest pain profile (linked to silent ischemia)")

with right_col:
    with st.container(border=True):
        st.subheader("Diagnostic Summary")
        m1, m2, m3 = st.columns(3)

        if probability < 0.35:
            tier = "Low Risk"
            delta_color = "normal"
            banner_fn = st.success
            banner_msg = "Low predicted probability of significant coronary artery narrowing."
        elif probability < 0.65:
            tier = "Moderate Risk"
            delta_color = "off"
            banner_fn = st.warning
            banner_msg = "Moderate risk profile—review flagged clinical markers below."
        else:
            tier = "Elevated Risk"
            delta_color = "inverse"
            banner_fn = st.error
            banner_msg = "Elevated cardiovascular risk profile—multiple clinical markers triggered."

        m1.metric("Predicted Risk", f"{risk_pct:.1f}%", delta=tier, delta_color=delta_color)
        m2.metric("Active Risk Flags", f"{len(risk_flags)}", delta=f"{len(favorable_flags)} favorable", delta_color="normal")
        m3.metric("Age-Target Max HR", f"{estimated_max_hr} bpm", delta=f"{thalach - estimated_max_hr:+d} bpm actual")

        st.progress(probability)
        banner_fn(banner_msg)

    tab1, tab2, tab3 = st.tabs(
        ["📊 Clinical Analysis", "🩺 Parameter Guide", "ℹ️ About the Model"]
    )

    with tab1:
        with st.container(border=True):
            st.markdown("**Patient Vitals vs. Clinical Reference Targets**")
            chart_df = pd.DataFrame(
                {
                    "Patient Value": [trestbps, chol, thalach],
                    "Reference Target": [120, 200, estimated_max_hr],
                },
                index=[
                    "Resting BP (mm Hg)",
                    "Cholesterol (mg/dl)",
                    "Max Heart Rate (bpm)",
                ],
            )
            st.bar_chart(chart_df, height=230)

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            with st.container(border=True):
                st.markdown("**⚠️ Flagged Risk Factors**")
                if risk_flags:
                    for item in risk_flags:
                        st.markdown(f"- {item}")
                else:
                    st.markdown("- No elevated markers detected")
        with f_col2:
            with st.container(border=True):
                st.markdown("**✅ Favorable Indicators**")
                if favorable_flags:
                    for item in favorable_flags:
                        st.markdown(f"- {item}")
                else:
                    st.markdown("- No baseline protective markers")

    with tab2:
        with st.container(border=True):
            st.markdown("**Clinical Input Reference**")
            guide_df = pd.DataFrame(
                {
                    "Parameter": [
                        "Oldpeak (ST Depression)",
                        "Peak ST Slope",
                        "Fluoroscopy Vessels (CA)",
                        "Thalassemia Scan",
                    ],
                    "What It Measures": [
                        "Drop in the ECG ST-segment during exercise compared to rest.",
                        "Direction of the ST-segment curve at peak physical exertion.",
                        "Count of major coronary arteries visible with contrast dye.",
                        "Blood supply efficiency to heart tissue under stress.",
                    ],
                    "Higher-Risk Pattern": [
                        "≥ 1.5 mm depression",
                        "Flat or Downsloping",
                        "1 to 3 vessels affected",
                        "Fixed or Reversible defect",
                    ],
                }
            )
            st.dataframe(guide_df, hide_index=True, use_container_width=True)

    with tab3:
        with st.container(border=True):
            st.markdown(
                "**Dataset & Modeling Architecture**\n"
                "- **Training Cohort:** UCI Heart Disease (Cleveland) dataset containing 297 validated patient records across 13 clinical and demographic attributes.\n"
                "- **Preprocessing:** Continuous and categorical clinical features standardized via `StandardScaler` fit strictly on the training split to prevent data leakage.\n"
                "- **Architecture:** Multi-layer feedforward neural network (`13 → 32 → 16 → 1`) trained with `ReLU` activations, `Dropout(0.2)` regularization, and binary cross-entropy loss."
            )