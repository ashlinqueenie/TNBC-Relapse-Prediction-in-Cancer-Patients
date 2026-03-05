import streamlit as st
import pickle
import pandas as pd

# Load trained model
with open('bagging_model.pkl', 'rb') as f:
    model = pickle.load(f)

st.set_page_config(page_title="Patient Outcome Prediction", layout="centered")

st.title("🏥 Patient Outcome Prediction App")
st.markdown("""
This application predicts whether a **patient will relapse or not**  
based on medical parameters. Fill in the details below and click **Predict Outcome**.
""")

# Sidebar for user inputs
st.sidebar.header("Enter Patient Details")

age = st.sidebar.slider('Age', 18, 100, 45)
tumor_size_cm = st.sidebar.slider('Tumor Size (cm)', 0.1, 10.0, 3.5)
lymph_nodes = st.sidebar.slider('Lymph Nodes', 0, 20, 4)
ki67_index = st.sidebar.slider('Ki67 Index (%)', 0, 100, 20)
stage = st.sidebar.selectbox('Stage', ['II', 'III'])
chemotherapy_type = st.sidebar.selectbox('Chemotherapy Type', ['TC', 'AC-T', 'CMF', 'FEC-D'])
hormone_receptor_status = st.sidebar.selectbox('Hormone Receptor Status', ['Negative', 'Positive'])
surgery_type = st.sidebar.selectbox('Surgery Type', ['Mastectomy', 'Lumpectomy'])

if st.button('🔍 Predict Outcome'):
    # Create input dataframe
    input_data = {
        'age': age,
        'tumor_size_cm': tumor_size_cm,
        'lymph_nodes': lymph_nodes,
        'ki67_index': ki67_index,
        'stage_II': 1 if stage == 'II' else 0,
        'stage_III': 1 if stage == 'III' else 0,
        'chemotherapy_type_AC-T': 1 if chemotherapy_type == 'AC-T' else 0,
        'chemotherapy_type_CMF': 1 if chemotherapy_type == 'CMF' else 0,
        'chemotherapy_type_FEC-D': 1 if chemotherapy_type == 'FEC-D' else 0,
        'chemotherapy_type_TC': 1 if chemotherapy_type == 'TC' else 0,
        'hormone_receptor_status_Positive': 1 if hormone_receptor_status == 'Positive' else 0,
        'hormone_receptor_status_Negative': 1 if hormone_receptor_status == 'Negative' else 0,
        'surgery_type_Mastectomy': 1 if surgery_type == 'Mastectomy' else 0,
        'surgery_type_Lumpectomy': 1 if surgery_type == 'Lumpectomy' else 0
    }

    input_df = pd.DataFrame([input_data])

    # ✅ Ensure input features exactly match what model expects
    for col in model.feature_names_in_:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[model.feature_names_in_]

    # Make prediction
    prediction = model.predict(input_df)[0]

    st.subheader("🧠 Prediction Result:")
    if str(prediction).lower() == "relapse":
        st.error("⚠️ The model predicts **Relapse**.")
    else:
        st.success("✅ The model predicts **No Relapse**.")
