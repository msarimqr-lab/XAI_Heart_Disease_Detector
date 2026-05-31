import streamlit as st
import pandas as pd
import joblib
import shap
import plotly.express as px
import plotly.graph_objects as go
import lime
import lime.lime_tabular
from datetime import date
import base64
import time

# --- 1. SETTINGS & MP4 RENDERER ---
st.set_page_config(page_title="XAI-Diagnose", layout="wide")

def render_mp4(file_path, width="100%"):
    try:
        with open(file_path, "rb") as f:
            data = f.read()
            b64 = base64.b64encode(data).decode()
            video_html = f'''
                <div style="display: flex; justify-content: center; background: transparent; padding: 10px;">
                    <video width="{width}" autoplay loop muted playsinline style="border-radius:12px; background: transparent;">
                        <source src="data:video/mp4;base64,{b64}" type="video/mp4">
                    </video>
                </div>
            '''
            st.markdown(video_html, unsafe_allow_html=True)
    except:
        st.error(f"⚠️ Animation File Missing at: {file_path}")

# --- 2. ADVANCED CSS (Floating Buttons & UI Blending) ---
st.markdown("""
    <style>
    /* 1. APP BACKGROUND */
    .stApp { background-color: #d1e9ff; } 
    [data-testid="stSidebar"] { background-color: #0f172a; color: white; }

    h1, h2, h3, .stSubheader {
        font-weight: 800 !important;
        color: #1e3a8a !important;
    }

    /* 2. THE ANIMATED BUTTONS (Idle Glow + Hover Lift) */
    @keyframes pulse-glow {
        0% { box-shadow: 0 0 0 0 rgba(30, 58, 138, 0.4); }
        70% { box-shadow: 0 0 0 15px rgba(30, 58, 138, 0); }
        100% { box-shadow: 0 0 0 0 rgba(30, 58, 138, 0); }
    }

    .stButton>button {
        background: linear-gradient(45deg, #1e3a8a, #2563eb);
        color: white;
        border-radius: 12px;
        font-weight: bold;
        height: 3.5em;
        width: 100%;
        border: none;
        animation: pulse-glow 2s infinite;
        transition: all 0.4s cubic-bezier(0.23, 1, 0.32, 1);
    }

    .stButton>button:hover {
        transform: translateY(-5px);
        background: linear-gradient(45deg, #2563eb, #1e3a8a);
        box-shadow: 0 15px 30px rgba(37, 99, 235, 0.4);
    }

    /* 3. INPUT FIELD STYLING */
    .stTextInput > div > div > input {
        background-color: white !important;
        border-radius: 10px !important;
        color: black !important;
        font-weight: bold !important;
    }

    /* 4. PROMINENT LABELS (Username, Password, etc.) */
    label[data-testid="stWidgetLabel"] p {
        font-weight: 900 !important;
        color: #1e3a8a !important; 
        font-size: 1.2rem !important; 
        text-transform: uppercase; 
        letter-spacing: 1px;
    }

    /* 5. CONTAINER BLENDING */
    div[data-testid="stVerticalBlock"] > div:has(div.stExpander) {
        background: rgba(255, 255, 255, 0.3);
        border-radius: 15px; padding: 25px; border: 1px solid rgba(255, 255, 255, 0.2);
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. SESSION STATE ---
if 'logged_in' not in st.session_state: st.session_state.logged_in = False
if 'scan_done' not in st.session_state: st.session_state.scan_done = False
if 'final_report' not in st.session_state: st.session_state.final_report = False

@st.cache_resource
def load_assets():
    model = joblib.load('heart_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_assets()

# --- 4. SECURE PORTAL LOGIN ---
if not st.session_state.logged_in:
    st.markdown("<br><br>", unsafe_allow_html=True)
    _, col_login, _ = st.columns([1, 1.3, 1])
    with col_login:
        render_mp4("hand-with-heart-for-medical-care-animation-gif-download-6158431.mp4", width="70%")
        st.markdown("<h1 style='text-align: center;'>XAI--Diagnose Portal</h1>", unsafe_allow_html=True)
        user = st.text_input("Username", placeholder="admin")
        pwd = st.text_input("Password", type="password")
        if st.button("Access Dashboard"):
            if user == "admin" and pwd == "cardio2026":
                st.session_state.logged_in = True
                st.rerun()
            else: st.error("Access Denied")
    st.stop()

# --- 5. SIDEBAR ---
with st.sidebar:
    render_mp4("boy-is-showing-heart-beat-waves-animation-gif-download-9911077.mp4", width="100%")
    st.header("Navigation")
    st.divider()
    st.markdown("### 🛠️ System Overview")
    st.info("**XAI Mode:** Active\n**Model:** XGBoost v2.0\n**Dataset:** UCI Cleveland")
    st.divider()
    st.subheader("📊 Clinical Interpretation")
    st.markdown("🔴 **Red Bar:** Increasing Risk")
    st.markdown("🟢 **Green Bar:** Protective Factor")
    st.markdown("`>` : Higher than threshold")
    st.markdown("`<=` : Within safe range")
    st.divider()
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.scan_done = False
        st.session_state.final_report = False
        st.rerun()

# --- 6. STEP 1: CLINICAL INPUTS ---
st.title("🩺 XAI-Diagnose: Heart Disease Intelligence")
with st.container():
    st.subheader("📋 Phase 1: Physiological Biomarkers")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        patient_id = st.text_input("Patient ID", "PAT-8821")
        dob = st.date_input("Date of Birth", value=date(1980, 1, 1), min_value=date(1920, 1, 1), max_value=date.today())
        age = date.today().year - dob.year - ((date.today().month, date.today().day) < (dob.month, dob.day))
        st.write(f"**Verified Age:** {age} years")
    with c2:
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.selectbox("Chest Pain Type", ["Typical", "Atypical", "Non-Anginal", "Asymptomatic"])
        bp = st.number_input("Resting BP", 80, 200, 120)
    with c3:
        chol = st.number_input("Cholesterol", 100, 500, 200)
        fbs = st.selectbox("Sugar > 120", ["False", "True"])
        ecg = st.selectbox("Resting ECG", ["Normal", "ST-T", "LVH"])
    with c4:
        max_hr = st.number_input("Max Heart Rate", 60, 220, 150)
        angina = st.selectbox("Exercise Angina", ["No", "Yes"])
        oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.0)
    slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("🔍 Run Diagnostic Scan"):
    with st.empty():
        render_mp4("heart-beat-check-animation-gif-download-6158416.mp4", width="250px")
        time.sleep(2)

    cp_idx = ["Typical", "Atypical", "Non-Anginal", "Asymptomatic"].index(cp)
    ecg_idx = ["Normal", "ST-T", "LVH"].index(ecg)
    slope_idx = ["Up", "Flat", "Down"].index(slope)
    input_data = pd.DataFrame([[age, 1 if sex=="Male" else 0, cp_idx, bp, chol, 1 if fbs=="True" else 0, ecg_idx, max_hr, 1 if angina=="Yes" else 0, oldpeak, slope_idx]],
                             columns=['age', 'sex', 'chest pain type', 'resting bp s', 'cholesterol', 'fasting blood sugar', 'resting ecg', 'max heart rate', 'exercise angina', 'oldpeak', 'ST slope'])
    input_scaled = input_data.copy()
    num_cols = ['age', 'resting bp s', 'cholesterol', 'fasting blood sugar', 'max heart rate', 'oldpeak']
    input_scaled[num_cols] = scaler.transform(input_data[num_cols])

    st.session_state.prob = float(model.predict_proba(input_scaled)[0][1])
    st.session_state.shap_vals = shap.TreeExplainer(model)(input_scaled)
    st.session_state.input_scaled = input_scaled
    st.session_state.scan_done = True
    st.rerun()

# --- 7. PHASE 2: ASSESSMENT ---
if st.session_state.scan_done:
    st.divider()
    res_l, res_r = st.columns([1, 1.2], gap="large")
    with res_l:
        fig_g = go.Figure(go.Indicator(
            mode = "gauge+number", value = st.session_state.prob * 100,
            title = {'text': "AI Biological Risk %", 'font': {'color': "#1e3a8a", 'weight': 'bold'}},
            gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': "#1e3a8a"},
                'steps' : [{'range': [0, 30], 'color': "#00cc96"}, {'range': [30, 70], 'color': "#ffa15a"}, {'range': [70, 100], 'color': "#ef553b"}]}
        ))
        fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_g, use_container_width=True)

    with res_r:
        st.subheader("🍏 Step 2: Patient Assessment")
        tabs = st.tabs(["🚭 Habits", "🏥 History", "🥗 Nutrition", "🏃 Activity", "🧠 Psychology", "🌡️ Vitals"])
        with tabs[0]:
            smoking = st.radio("Smoking Status", ["No", "Former", "Current"], horizontal=True)
            alcohol = st.selectbox("Alcohol Frequency", ["None", "Occasional", "Daily"])
        with tabs[1]:
            family_hx = st.checkbox("Family History of Cardiac Disease")
            diabetes = st.checkbox("Personal History of Diabetes")
        with tabs[2]:
            salt = st.select_slider("Salt Intake", options=["Low", "Moderate", "High"])
            water = st.number_input("Water (Liters)", 1, 5, 2)
        with tabs[3]:
            exercise = st.select_slider("Activity Level", options=["None", "Occasional", "Frequent", "Athlete"])
            steps = st.number_input("Daily Steps", 0, 20000, 5000)
        with tabs[4]:
            render_mp4("medical-analysis-animation-gif-download-6158419.mp4", width="120px")
            stress = st.slider("Current Stress Level", 1, 10, 5)
            sleep = st.number_input("Average Sleep Duration", 4, 12, 7)
        with tabs[5]:
            breath = st.radio("Shortness of breath?", ["No", "Yes"])
            fatigue = st.radio("Unexplained Fatigue?", ["No", "Yes"])

        if st.button("📋 Generate Final Diagnosis"):
            st.session_state.final_report = True

# --- 8. RESULTS & DETAILED EXPORT ---
if st.session_state.final_report:
    st.divider()
    st.subheader("🔬 Final Clinical Analysis")

    rep_l, rep_r = st.columns([1.8, 1.2])
    with rep_l:
        f_names = st.session_state.input_scaled.columns
        s_vals = st.session_state.shap_vals.values[0]
        imp_df = pd.DataFrame({'Biomarker': f_names, 'Impact': s_vals}).sort_values(by='Impact')
        imp_df['Color'] = ['#ef553b' if x > 0 else '#00cc96' for x in imp_df['Impact']]

        fig_bar = px.bar(imp_df.tail(6), x='Impact', y='Biomarker', orientation='h',
                         title="<b>Key Biomarker Drivers</b>",
                         color='Color', color_discrete_map="identity")
        fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#1e3a8a", family="Arial", size=13), xaxis=dict(showgrid=False, tickfont=dict(weight='bold')), yaxis=dict(tickfont=dict(weight='bold')))
        st.plotly_chart(fig_bar, use_container_width=True)

    with rep_r:
        render_mp4("doctor-explains-about-heart-disease-animation-gif-download-9911110.mp4", width="200px")

        st.markdown("### 💡 Suggestions & Precautions")

        risk = st.session_state.prob
        sugg_text = ""
        if risk > 0.75:
            sugg_text = """
            - **Medical:** Urgent consultation with a cardiologist for a stress test and possible coronary angiography.
            - **Habits:** Absolute cessation of nicotine and alcohol; initiate a supervised cardiac rehabilitation program.
            - **Dietary:** Strict DASH or Mediterranean diet; salt intake must be limited to less than 1500mg per day.
            - **Monitoring:** Daily monitoring of blood pressure and heart rate; report any chest pain or palpitations immediately.
            """
            st.error(f"**🛑 High Alert:** Required Actions")
            st.markdown(sugg_text)
        elif risk > 0.4:
            sugg_text = """
            - **Medical:** Schedule a comprehensive cardiovascular screening within 30 days. Consider low-dose preventive therapy.
            - **Habits:** Reduce alcohol consumption to 'Occasional' or 'None'; increase sleep to at least 7-8 hours.
            - **Dietary:** Increase intake of omega-3 fatty acids and soluble fiber; reduce processed sugars.
            - **Monitoring:** Monthly blood pressure tracking; daily step count of at least 8,000.
            """
            st.warning(f"**⚠️ Moderate Risk:** Action Plan")
            st.markdown(sugg_text)
        else:
            sugg_text = """
            - **Medical:** Continue annual check-ups to monitor baseline biomarkers.
            - **Habits:** Maintain physical activity; athlete-level cardio is encouraged.
            - **Dietary:** Focus on whole foods; ensure hydration stays above 2 liters per day.
            - **Monitoring:** Annual lipid profile and ECG during routine physicals.
            """
            st.success(f"**✅ Low Risk:** Wellness Plan")
            st.markdown(sugg_text)

        # CONSTRUCT EXPORT
        export_content = f"""XAI-DIAGNOSE CLINICAL REPORT
----------------------------------
DATE: {date.today()} | PATIENT ID: {patient_id}
----------------------------------
PHASE 1: BIOMARKERS
- Age: {age} | Sex: {sex}
- Chest Pain: {cp} | Resting BP: {bp}
- Cholesterol: {chol} | Sugar > 120: {fbs}
- ECG: {ecg} | Max HR: {max_hr}
- Exercise Angina: {angina} | Oldpeak: {oldpeak}
- ST Slope: {slope}
----------------------------------
PHASE 2: LIFESTYLE
- Smoking: {smoking} | Alcohol: {alcohol}
- Family History: {'Yes' if family_hx else 'No'}
- Diabetes: {'Yes' if diabetes else 'No'}
- Activity: {exercise} ({steps} steps/day)
- Salt Intake: {salt} | Water: {water}L
- Stress Level: {stress}/10 | Sleep: {sleep} hrs
- Symptoms: Breath({breath}), Fatigue({fatigue})
----------------------------------
DIAGNOSTIC OUTPUT
- Biological Risk Score: {risk*100:.1f}%
- Clinical Advice: {sugg_text}
----------------------------------
TRUST FOOTER: Verification by a licensed professional is required."""

        st.download_button("📥 Export Full Clinical Report", data=export_content, file_name=f"XAI_Report_{patient_id}.txt")

    with st.expander("🛠️ View LIME Case Details"):
        lime_exp = lime.lime_tabular.LimeTabularExplainer(st.session_state.input_scaled.values, feature_names=f_names, mode='classification').explain_instance(st.session_state.input_scaled.values[0], model.predict_proba)
        st.components.v1.html(lime_exp.as_html(), height=400, scrolling=True)

    st.markdown("---")
    st.caption("**⚖️ Clinical Disclaimer:** Verified diagnostic results for licensed medical professional use only.")
