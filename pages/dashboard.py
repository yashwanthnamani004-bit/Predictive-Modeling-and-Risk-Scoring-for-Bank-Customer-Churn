import streamlit as st
from utils.data_loader import load_data

def dashboard_page():

    df = load_data()

    st.title("🏦 Predictive Modeling and Risk Scoring for Bank Customer Churn Dashboard")

    st.markdown(
        """
        This dashboard predicts customer churn using machine learning
        and provides business insights for customer retention.
        """
    )

    total = len(df)
    churned = df["Exited"].sum()
    retained = total - churned
    churn_rate = (churned / total) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total:,}")
    col2.metric("Retained Customers", f"{retained:,}")
    col3.metric("Churned Customers", f"{churned:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())