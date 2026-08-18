import streamlit as st
import pandas as pd
import numpy as np

from utils.data_loader import load_data


def feature_engineering_page():

    st.title("🛠️ Feature Engineering")

    # ---------------------------------------------------------
    # Load Dataset
    # ---------------------------------------------------------
    df = load_data()

    if df is None or df.empty:
        st.error("Dataset could not be loaded.")
        return

    st.success("Dataset loaded successfully.")

    # Keep original data safe
    df_engineered = df.copy()

    # ---------------------------------------------------------
    # Original Features
    # ---------------------------------------------------------
    st.subheader("📋 Original Features")

    st.write(
        f"Original dataset contains **{df_engineered.shape[0]} customers** "
        f"and **{df_engineered.shape[1]} features**."
    )

    st.dataframe(
        df_engineered.head(10),
        width="stretch"
    )

    # ---------------------------------------------------------
    # 1. Customer Age Group
    # ---------------------------------------------------------
    if "Age" in df_engineered.columns:

        df_engineered["AgeGroup"] = pd.cut(
            df_engineered["Age"],
            bins=[0, 25, 35, 45, 55, 100],
            labels=[
                "Young",
                "Adult",
                "Middle Age",
                "Senior",
                "Very Senior"
            ]
        )

    # ---------------------------------------------------------
    # 2. Balance Category
    # ---------------------------------------------------------
    if "Balance" in df_engineered.columns:

        df_engineered["BalanceCategory"] = pd.cut(
            df_engineered["Balance"],
            bins=[-1, 0, 50000, 100000, 150000, np.inf],
            labels=[
                "Zero Balance",
                "Low Balance",
                "Medium Balance",
                "High Balance",
                "Very High Balance"
            ]
        )

    # ---------------------------------------------------------
    # 3. Credit Score Category
    # ---------------------------------------------------------
    if "CreditScore" in df_engineered.columns:

        df_engineered["CreditScoreCategory"] = pd.cut(
            df_engineered["CreditScore"],
            bins=[0, 579, 669, 739, 799, 900],
            labels=[
                "Poor",
                "Fair",
                "Good",
                "Very Good",
                "Excellent"
            ]
        )

    # ---------------------------------------------------------
    # 4. Product Utilization
    # ---------------------------------------------------------
    if "NumOfProducts" in df_engineered.columns:

        df_engineered["ProductUtilization"] = np.where(
            df_engineered["NumOfProducts"] == 1,
            "Low",
            np.where(
                df_engineered["NumOfProducts"] == 2,
                "Medium",
                "High"
            )
        )

    # ---------------------------------------------------------
    # 5. Customer Engagement
    # ---------------------------------------------------------
    if "IsActiveMember" in df_engineered.columns:

        if "HasCrCard" in df_engineered.columns:

            df_engineered["EngagementScore"] = (
                df_engineered["IsActiveMember"]
                + df_engineered["HasCrCard"]
            )

    # ---------------------------------------------------------
    # 6. Customer Relationship Strength
    # ---------------------------------------------------------
    relationship_columns = []

    if "IsActiveMember" in df_engineered.columns:
        relationship_columns.append("IsActiveMember")

    if "HasCrCard" in df_engineered.columns:
        relationship_columns.append("HasCrCard")

    if "NumOfProducts" in df_engineered.columns:

        df_engineered["MultipleProducts"] = (
            df_engineered["NumOfProducts"] > 1
        ).astype(int)

        relationship_columns.append("MultipleProducts")

    if relationship_columns:

        df_engineered["RelationshipStrength"] = (
            df_engineered[relationship_columns]
            .sum(axis=1)
        )

    # ---------------------------------------------------------
    # 7. Balance to Salary Ratio
    # ---------------------------------------------------------
    if (
        "Balance" in df_engineered.columns
        and "EstimatedSalary" in df_engineered.columns
    ):

        df_engineered["BalanceSalaryRatio"] = (
            df_engineered["Balance"]
            / (df_engineered["EstimatedSalary"] + 1)
        )

    # ---------------------------------------------------------
    # 8. Estimated Wealth Indicator
    # ---------------------------------------------------------
    if (
        "Balance" in df_engineered.columns
        and "EstimatedSalary" in df_engineered.columns
    ):

        df_engineered["FinancialStrength"] = (
            df_engineered["Balance"]
            + df_engineered["EstimatedSalary"]
        )

    # ---------------------------------------------------------
    # Feature Engineering Summary
    # ---------------------------------------------------------
    st.subheader("✨ Engineered Features")

    original_features = set(df.columns)
    engineered_features = [
        col for col in df_engineered.columns
        if col not in original_features
    ]

    if engineered_features:

        feature_summary = pd.DataFrame({
            "Feature": engineered_features,
            "Description": [
                "Customer age category"
                if feature == "AgeGroup"

                else "Customer balance category"
                if feature == "BalanceCategory"

                else "Credit score category"
                if feature == "CreditScoreCategory"

                else "Product usage level"
                if feature == "ProductUtilization"

                else "Customer engagement score"
                if feature == "EngagementScore"

                else "Customer relationship strength"
                if feature == "RelationshipStrength"

                else "Balance compared with salary"
                if feature == "BalanceSalaryRatio"

                else "Combined balance and salary indicator"
                if feature == "FinancialStrength"

                else "Multiple product indicator"
                if feature == "MultipleProducts"

                else "Derived feature"

                for feature in engineered_features
            ]
        })

        st.dataframe(
            feature_summary,
            width="stretch"
        )

    # ---------------------------------------------------------
    # Feature Metrics
    # ---------------------------------------------------------
    st.subheader("📊 Feature Engineering Summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Original Features",
            len(original_features)
        )

    with col2:
        st.metric(
            "New Features",
            len(engineered_features)
        )

    with col3:
        st.metric(
            "Total Features",
            len(df_engineered.columns)
        )

    # ---------------------------------------------------------
    # Engineered Dataset
    # ---------------------------------------------------------
    st.subheader("🔎 Engineered Dataset Preview")

    st.dataframe(
        df_engineered.head(20),
        width="stretch"
    )

    # ---------------------------------------------------------
    # Relationship Strength Distribution
    # ---------------------------------------------------------
    if "RelationshipStrength" in df_engineered.columns:

        st.subheader("🤝 Relationship Strength Distribution")

        relationship_counts = (
            df_engineered["RelationshipStrength"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            relationship_counts,
            width="stretch"
        )

    # ---------------------------------------------------------
    # Engagement Score Distribution
    # ---------------------------------------------------------
    if "EngagementScore" in df_engineered.columns:

        st.subheader("📈 Customer Engagement Distribution")

        engagement_counts = (
            df_engineered["EngagementScore"]
            .value_counts()
            .sort_index()
        )

        st.bar_chart(
            engagement_counts,
            width="stretch"
        )

    st.success("Feature engineering completed successfully.")

    return df_engineered