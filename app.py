import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from io import BytesIO

# Page Configuration
st.set_page_config(page_title="Advanced Heart Disease Predictor", page_icon="❤️", layout="centered")

# Custom CSS for Modern UI
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        background-color: #e63946;
        color: white;
        font-size: 18px;
        font-weight: bold;
        border-radius: 8px;
        padding: 10px 24px;
        width: 100%;
        transition: 0.3s;
    }
    .stButton>button:hover { background-color: #d62828; color: white; }
    .header-text { text-align: center; color: #1d3557; font-weight: 800; }
    .alert-box { padding: 10px; border-radius: 5px; margin-bottom: 5px; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='header-text'>❤️ PhD-Level Heart Disease Research Portal</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #4a5568;'>Advanced Clinical Data Input for Machine Learning Prediction</p>", unsafe_allow_html=True)
st.write("---")

# Load Dataset & Train Base Model
@st.cache_data
def load_and_train():
    csv_path = 'mj.version/heart.csv'
    if not os.path.exists(csv_path):
        st.error(f"🚨 Critical Error: '{csv_path}' not found!")
        return None, None, None
        
    df = pd.read_csv(csv_path)
    X = df.drop(columns=['target'])
    y = df['target']
    
    model = DecisionTreeClassifier(random_state=42, max_depth=5)
    model.fit(X, y)
    importance = model.feature_importances_
    return model, X.columns, importance

model, feature_names, feature_importance = load_and_train()

# Rule-based Clinical Alerts Generator
def get_clinical_alerts(trestbps, chol, thalach, cp_val):
    alerts = []
    if trestbps >= 140:
        alerts.append("⚠️ Severe Hypertension (High Blood Pressure Risk)")
    if chol >= 240:
        alerts.append("⚠️ Critical Hypercholesterolemia (High Cholesterol Risk)")
    if thalach >= 180:
        alerts.append("⚠️ Tachycardia Suspicion (Abnormally High Heart Rate)")
    if cp_val > 0:
        alerts.append("⚠️ Symptomatic Angina (Active Chest Pain Detected)")
    return alerts

# PDF Generator Function
def generate_pdf(patient_data, pred_text, is_high_risk, alerts):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=30, leftMargin=30, topMargin=30, bottomMargin=30)
    story = []
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('TitleStyle', parent=styles['Heading1'], fontSize=24, leading=28, textColor=colors.HexColor('#1d3557'), alignment=1)
    sub_style = ParagraphStyle('SubStyle', parent=styles['Normal'], fontSize=10, textColor=colors.HexColor('#4a5568'), alignment=1)
    heading_style = ParagraphStyle('HeadingStyle', parent=styles['Heading2'], fontSize=14, leading=18, textColor=colors.HexColor('#1d3557'), spaceBefore=15, spaceAfter=10)
    
    # Title & Header
    story.append(Paragraph("<b>PATIENT MEDICAL DIAGNOSTIC REPORT</b>", title_style))
    story.append(Paragraph("AI-Driven Heart Disease Prediction Portal", sub_style))
    story.append(Spacer(1, 20))
    
    # Result Banner Styling
    bg_color = colors.HexColor('#f8d7da') if is_high_risk else colors.HexColor('#d1e7dd')
    text_color = colors.HexColor('#842029') if is_high_risk else colors.HexColor('#0f5132')
    
    result_style = ParagraphStyle('ResultStyle', parent=styles['Normal'], fontSize=12, leading=16, textColor=text_color, alignment=1)
    result_table = Table([[Paragraph(f"<b>DIAGNOSTIC RESULT:</b><br/>{pred_text}", result_style)]], colWidths=[500])
    result_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg_color),
        ('PADDING', (0,0), (-1,-1), 12),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('BOX', (0,0), (-1,-1), 1, text_color),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 15))
    
    # Clinical Alerts in PDF
    if alerts:
        story.append(Paragraph("<b>AI Clinical Risk Analysis:</b>", heading_style))
        for alert in alerts:
            story.append(Paragraph(f"<font color='#e63946'>• {alert}</font>", styles['Normal']))
        story.append(Spacer(1, 15))
    
    # Patient Data Table
    story.append(Paragraph("<b>Submitted Clinical Parameters:</b>", heading_style))
    
    table_data = [["Parameter", "Value", "Parameter", "Value"]]
    keys = list(patient_data.keys())
    for i in range(0, len(keys), 2):
        row = [keys[i], str(patient_data[keys[i]])]
        if i+1 < len(keys):
            row.extend([keys[i+1], str(patient_data[keys[i+1]])])
        else:
            row.extend(["", ""])
        table_data.append(row)
        
    t = Table(table_data, colWidths=[150, 100, 150, 100])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1d3557')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,0), 6),
        ('BACKGROUND', (0,1), (-1,-1), colors.HexColor('#f8f9fa')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dee2e6')),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 9),
    ]))
    story.append(t)
    
    story.append(Spacer(1, 30))
    story.append(Paragraph("<font size=8 color='#6c757d'>*Disclaimer: This report is generated by a Machine Learning model for educational and research purposes. Please consult a professional physician for real medical advice.</font>", styles['Normal']))
    
    doc.build(story)
    buffer.seek(0)
    return buffer

if model is not None:
    st.subheader("📋 Patient Clinical Parameters (All 13 Features)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("1. Age (Umar)", 1, 100, 50, help="Patient ki umer saalon me.")
        sex = st.selectbox("2. Sex", ["Female (0)", "Male (1)"], index=1, help="0 = Female, 1 = Male")
        cp = st.selectbox("3. Chest Pain Type (CP)", ["Typical Angina (0)", "Atypical Angina (1)", "Non-anginal Pain (2)", "Asymptomatic (3)"], help="0: Normal chest pain, 3: High risk pain without symptoms.")
        trestbps = st.number_input("4. Resting Blood Pressure (mm Hg)", 80, 200, 120, help="Normal range is around 120 mmHg. Above 140 is High BP.")
        chol = st.number_input("5. Serum Cholesterol (mg/dl)", 100, 600, 200, help="Normal range is below 200 mg/dl. Above 240 is critical.")
        fbs = st.selectbox("6. Fasting Blood Sugar > 120 mg/dl", ["False (0)", "True (1)"], help="Fasting sugar agar 120 se zyada ho toh True (1) select karein.")
        restecg = st.selectbox("7. Resting ECG Results", ["Normal (0)", "ST-T Wave Abnormality (1)", "Left Ventricular Hypertrophy (2)"], help="ECG report ka status.")

    with col2:
        thalach = st.slider("8. Maximum Heart Rate Achieved", 60, 220, 150, help="Normal maximum heart rate during exercise.")
        exang = st.selectbox("9. Exercise Induced Angina", ["No (0)", "Yes (1)"], help="Kya exercise ke dauran seene me dard hota hai?")
        oldpeak = st.slider("10. ST Depression Induced by Exercise", 0.0, 6.2, 1.0, step=0.1, help="ECG plot me ST segment ka depression value.")
        slope = st.selectbox("11. Slope of Peak Exercise ST Segment", ["Upsloping (0)", "Flat (1)", "Downsloping (2)"])
        ca = st.selectbox("12. Number of Major Vessels Colored by Flourosopy (0-4)", [0, 1, 2, 3, 4], help="Fluoroscopy test me highlight hone wali vessels ki tadad.")
        thal = st.selectbox("13. Thalassemia Type", ["Normal (1)", "Fixed Defect (2)", "Reversible Defect (3)"], index=1)

    # Convert Inputs
    sex_val = 1 if "Male" in sex else 0
    cp_val = int(cp.split('(')[-1].replace(')', ''))
    fbs_val = 1 if "True" in fbs else 0
    restecg_val = int(restecg.split('(')[-1].replace(')', ''))
    exang_val = 1 if "Yes" in exang else 0
    slope_val = int(slope.split('(')[-1].replace(')', ''))
    thal_val = int(thal.split('(')[-1].replace(')', ''))

    input_data = np.array([[age, sex_val, cp_val, trestbps, chol, fbs_val, restecg_val, 
                            thalach, exang_val, oldpeak, slope_val, ca, thal_val]])

    # Generate Clinical Alerts based on current input values
    active_alerts = get_clinical_alerts(trestbps, chol, thalach, cp_val)

    patient_records = {
        "Age": age, "Sex": sex, "Chest Pain Type": cp, "Resting BP": f"{trestbps} mmHg",
        "Cholesterol": f"{chol} mg/dl", "Fasting Blood Sugar": fbs, "Resting ECG": restecg,
        "Max Heart Rate": thalach, "Exercise Angina": exang, "ST Depression": oldpeak,
        "ST Slope": slope, "Major Vessels (0-4)": ca, "Thalassemia Type": thal
    }

    st.write("---")
    
    if 'prediction_done' not in st.session_state:
        st.session_state.prediction_done = False
        st.session_state.pred_text = ""
        st.session_state.is_high_risk = False

    if st.button("🔍 Run AI Diagnostics"):
        prediction = model.predict(input_data)
        st.session_state.prediction_done = True
        
        if prediction[0] == 1:
            st.session_state.pred_text = "ALERT: The AI model predicts high RISK of Heart Disease. Please consult a cardiologist immediately."
            st.session_state.is_high_risk = True
        else:
            st.session_state.pred_text = "GOOD NEWS: The AI model predicts LOW OR NO RISK of Heart Disease. Parameters appear stable."
            st.session_state.is_high_risk = False

    # Output Section
    if st.session_state.prediction_done:
        if st.session_state.is_high_risk:
            st.error(f"🚨 **{st.session_state.pred_text}**")
            
            # Show specific clinical risk factors if high risk
            if active_alerts:
                st.markdown("### 🏥 Specific Clinical Risk Factors Detected:")
                for alert in active_alerts:
                    st.markdown(f"<div class='alert-box' style='background-color: #f8d7da; color: #842029;'>{alert}</div>", unsafe_allow_html=True)
        else:
            st.success(f"✅ **{st.session_state.pred_text}**")
            st.balloons()
            
        st.write("")
        # PDF Download Button
        pdf_data = generate_pdf(patient_records, st.session_state.pred_text, st.session_state.is_high_risk, active_alerts)
        st.download_button(
            label="📥 Download Patient Medical Report (PDF)",
            data=pdf_data,
            file_name="Heart_Disease_AI_Detailed_Report.pdf",
            mime="application/pdf"
        )
            
        # Graph
        st.write("---")
        st.subheader("📊 Research Analytics: Feature Importance Chart")
        fig, ax = plt.subplots(figsize=(10, 5))
        colors_list = ['#e63946' if x > 0.1 else '#4a5568' for x in feature_importance]
        y_pos = np.arange(len(feature_names))
        
        ax.barh(y_pos, feature_importance, align='center', color=colors_list)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feature_names)
        ax.invert_yaxis()
        ax.set_xlabel('Importance Score')
        ax.set_title('Decision Tree Feature Weights')
        plt.tight_layout()
        st.pyplot(fig)