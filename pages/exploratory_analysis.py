import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from utils.data_loader import load_data


def exploratory_analysis_page():

    st.title("📊 Exploratory Data Analysis")

    # Load dataset
    df = load_data()

    if df is None or df.empty:
        st.error("Dataset could not be loaded.")
        return

    st.success(f"Dataset loaded successfully: {df.shape[0]} rows × {df.shape[1]} columns")

    # ---------------------------------------------------------
    # Dataset Overview
    # ---------------------------------------------------------
    st.subheader("📋 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Customers", len(df))

    with col2:
        st.metric("Total Features", len(df.columns))

    with col3:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    # ---------------------------------------------------------
    # Churn Distribution
    # ---------------------------------------------------------
    st.subheader("🎯 Customer Churn Distribution")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="Exited", ax=ax)
    ax.set_title("Customer Churn Distribution")
    ax.set_xlabel("Exited")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)
    plt.close(fig)

    # ---------------------------------------------------------
    # Gender Distribution
    # ---------------------------------------------------------
    st.subheader("👥 Gender Distribution")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="Gender", ax=ax)
    ax.set_title("Gender Distribution")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)
    plt.close(fig)

    # ---------------------------------------------------------
    # Geography Distribution
    # ---------------------------------------------------------
    st.subheader("🌍 Geography Distribution")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="Geography", ax=ax)
    ax.set_title("Geography Distribution")
    ax.set_xlabel("Geography")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)
    plt.close(fig)

    # ---------------------------------------------------------
    # Age Distribution
    # ---------------------------------------------------------
    st.subheader("🎂 Age Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="Age", bins=30, ax=ax)
    ax.set_title("Age Distribution")
    ax.set_xlabel("Age")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)
    plt.close(fig)

    # ---------------------------------------------------------
    # Credit Score Distribution
    # ---------------------------------------------------------
    st.subheader("💳 Credit Score Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="CreditScore", bins=30, ax=ax)
    ax.set_title("Credit Score Distribution")
    ax.set_xlabel("Credit Score")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)
    plt.close(fig)

    # ---------------------------------------------------------
    # Balance Distribution
    # ---------------------------------------------------------
    st.subheader("💰 Balance Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="Balance", bins=30, ax=ax)
    ax.set_title("Balance Distribution")
    ax.set_xlabel("Balance")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)
    plt.close(fig)

    # ---------------------------------------------------------
    # Salary Distribution
    # ---------------------------------------------------------
    st.subheader("💵 Estimated Salary Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x="EstimatedSalary", bins=30, ax=ax)
    ax.set_title("Estimated Salary Distribution")
    ax.set_xlabel("Estimated Salary")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)
    plt.close(fig)

    # ---------------------------------------------------------
    # Statistical Summary
    # ---------------------------------------------------------
    st.subheader("📈 Statistical Summary")

    st.dataframe(df.describe(), width="stretch")

    # ---------------------------------------------------------
    # Missing Values
    # ---------------------------------------------------------
    st.subheader("🧹 Missing Values")

    missing_values = df.isnull().sum()

    missing_df = missing_values[
        missing_values > 0
    ].reset_index()

    missing_df.columns = ["Feature", "Missing Values"]

    if missing_df.empty:
        st.success("No missing values found in the dataset.")
    else:
        st.dataframe(missing_df, width="stretch")

    st.success("EDA completed successfully.")