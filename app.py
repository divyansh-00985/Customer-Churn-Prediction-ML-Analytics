import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(
    page_title="Enterprise Revenue & Churn Retention Engine",
    page_icon="💸",
    layout="wide"
)

# Title & Description
st.title("💸 Enterprise Revenue & Churn Decision Engine")
st.markdown("""
This application combines **XGBoost machine learning**, **SHAP game theory**, and **Financial Impact Modeling**
to identify churn risks, quantify financial revenue loss, and recommend targeted retention strategies.
""")

# Load Model Artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load('/Users/deepu/Desktop/Customer_Churn_Project/data/xgb_model.pkl')
    scaler = joblib.load('/Users/deepu/Desktop/Customer_Churn_Project/data/scaler.pkl')
    feature_names = joblib.load('/Users/deepu/Desktop/Customer_Churn_Project/data/feature_names.pkl')
    return model, scaler, feature_names

try:
    model, scaler, feature_names = load_artifacts()
    st.sidebar.success("Model & Scaler loaded successfully!")
except Exception as e:
    st.error(f"Error loading artifacts: {e}")

# Sidebar - Base Customer Attributes
st.sidebar.header("📋 Baseline Customer Profile")

tenure = st.sidebar.slider("Tenure (Months)", min_value=1, max_value=72, value=6)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=85.0)
is_electronic_check = st.sidebar.selectbox("Payment Method: Electronic Check?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

# Sidebar - Interactive "What-If" Simulation Controls
st.sidebar.markdown("---")
st.sidebar.header("🧪 'What-If' Strategy Simulation")
apply_discount = st.sidebar.checkbox("Apply 15% Monthly Discount Strategy")
switch_autopay = st.sidebar.checkbox("Switch Customer to Automatic Bank Pay")

# Calculate Adjusted Input Values based on "What-If" Toggles
effective_monthly_charges = monthly_charges * 0.85 if apply_discount else monthly_charges
effective_is_electronic_check = 0 if switch_autopay else is_electronic_check

effective_total_charges = tenure * effective_monthly_charges
high_monthly_bill = 1 if effective_monthly_charges > 70 else 0
avg_charge_per_month = effective_total_charges / tenure if tenure > 0 else effective_monthly_charges

if tenure <= 12:
    tenure_cohort = 0
elif tenure <= 24:
    tenure_cohort = 1
elif tenure <= 48:
    tenure_cohort = 2
else:
    tenure_cohort = 3

# Construct Input DataFrame
raw_input = pd.DataFrame([{
    'tenure': tenure,
    'MonthlyCharges': effective_monthly_charges,
    'TotalCharges': effective_total_charges,
    'Avg_Charge_Per_Month': avg_charge_per_month,
    'Is_Electronic_Check': effective_is_electronic_check,
    'High_Monthly_Bill': high_monthly_bill,
    'Tenure_Cohort_Encoded': tenure_cohort
}])

# Scale numerical columns
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Avg_Charge_Per_Month']
scaled_input = raw_input.copy()
scaled_input[num_cols] = scaler.transform(raw_input[num_cols])
scaled_input = scaled_input[feature_names]

# Predict Churn Probability
prob = model.predict_proba(scaled_input)[0][1]
churn_percentage = prob * 100

# Main Navigation Tabs
tab1, tab2, tab3 = st.tabs(["🎯 Prediction & Financial ROI", "💡 Prescriptive Recommendations", "📊 SHAP Explanation"])

with tab1:
    st.subheader("Customer Risk & Financial Loss Evaluation")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(label="Predicted Churn Risk", value=f"{churn_percentage:.1f}%")
        
    with col2:
        # Calculate Expected Revenue Loss (1-year horizon)
        expected_annual_loss = effective_monthly_charges * 12 * prob
        st.metric(label="Expected 1-Year Revenue Loss", value=f"${expected_annual_loss:.2f}")
        
    with col3:
        if prob > 0.5:
            st.error("⚠️ **HIGH RISK:** Customer is at severe risk of churning.")
        else:
            st.success("✅ **LOW RISK:** Customer is likely to stay retained.")

    st.markdown("---")
    st.subheader("🧪 'What-If' Simulation Summary")
    if apply_discount or switch_autopay:
        st.info(f"Simulated Active Interventions: Discount Applied = **{apply_discount}** | Autopay Enabled = **{switch_autopay}**")
    else:
        st.caption("Use the checkboxes in the sidebar to simulate retention interventions in real time.")

with tab2:
    st.subheader("💡 Automated Prescriptive Retention Strategies")
    st.write("Based on model outputs and feature impacts, the engine recommends these targeted interventions:")
    
    if prob > 0.40:
        if is_electronic_check == 1 and not switch_autopay:
            st.warning("👉 **Action 1 (Payment Channel):** High churn risk is heavily driven by Electronic Check payments. Offer a **$5/month credit** if the user sets up Automatic Bank Payments.")
        if monthly_charges > 70 and not apply_discount:
            st.warning("👉 **Action 2 (Pricing Sensitivity):** High recurring bill detected. Offer a **15% contract renewal discount** tied to a 12-month commitment.")
        if tenure <= 12:
            st.warning("👉 **Action 3 (Onboarding Risk):** Customer is in their high-friction first year (`tenure <= 12 months`). Enroll them in a proactive onboarding customer success program.")
    else:
        st.success("🎉 **No Intervention Required:** This customer is in a low-risk retention bracket. Maintain standard service engagement.")

with tab3:
    st.subheader("SHAP Feature Importance Explanation")
    st.write("This plot breaks down how each feature mathematically influenced the risk score:")
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(scaled_input)
    
    fig, ax = plt.subplots(figsize=(8, 4))
    shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(fig)
