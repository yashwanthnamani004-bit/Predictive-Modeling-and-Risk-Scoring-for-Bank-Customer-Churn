import streamlit as st

from pages.dashboard import dashboard_page
from pages.dataset_overview import dataset_page
from pages.exploratory_analysis import exploratory_analysis_page
from pages.preprocessing import preprocessing_data_page
from pages.model_training import model_training_page
from pages.model_evaluation import model_evaluation_page
from pages.churn_risk_calculator import churn_risk_calculator_page
from pages.feature_importance import feature_importance_page
from pages.what_if_simulator import what_if_simulator_page
from pages.recommendations import recommendation_page
from pages.feature_engineering import feature_engineering_page
from pages.probability_distribution import probability_distribution_page
from pages.shap_analysis import shap_analysis_page
from pages.partial_dependence import partial_dependence_page

st.set_page_config(
    page_title="Predictive Modeling and Risk Scoring for Bank Customer Churn",
    page_icon="🏦",
    layout="wide"
)
with st.sidebar:
    st.image("assets/bank_logo.png", width=120)
    st.title("Predictive Modeling and Risk Scoring for Bank Customer Churn")
    st.markdown("### Analytics Dashboard")
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Dataset Overview",
        "Exploratory Data Analysis",
        "Data Preprocessing",
        "Model Training",
        "Model Evaluation",
        "Churn Risk Calculator",
        "Feature Importance",
        "What-if Simulator",
        "Feature Engineering", 
        "Probability Distribution",
        "SHAP Analysis",
        "Partial Dependence",
        "Business Recommendations"
    ]
)

if page == "Dashboard":
    dashboard_page()

elif page == "Dataset Overview":
    dataset_page()

elif page == "Exploratory Data Analysis":
    exploratory_analysis_page()

elif page == "Data Preprocessing":
    preprocessing_data_page()

elif page == "Model Training":
    model_training_page()

elif page == "Model Evaluation":
    model_evaluation_page()

elif page == "Churn Risk Calculator":
    churn_risk_calculator_page()

elif page == "Feature Importance":
    feature_importance_page()

elif page == "What-if Simulator":
    what_if_simulator_page()

elif page == "Business Recommendations":
    recommendation_page()
elif page == "Feature Engineering":
    feature_engineering_page()
elif page == "Probability Distribution":
    probability_distribution_page()

elif page == "SHAP Analysis":
    shap_analysis_page()

elif page == "Partial Dependence":
    partial_dependence_page()

# Hide Streamlit's default multipage navigation
st.markdown("""
<style>
[data-testid="stSidebarNav"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)