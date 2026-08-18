import streamlit as st
import pandas as pd
from utils.data_loader import load_data

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def preprocessing_data_page():

    st.title("🧹 Data Preprocessing")

    # Load dataset
    df = load_data()

    if df is None or df.empty:
        st.error("Dataset could not be loaded.")
        return

    st.success("Dataset loaded successfully.")

    # ---------------------------------------------------------
    # Original Dataset
    # ---------------------------------------------------------
    st.subheader("📋 Original Dataset")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    with col3:
        st.metric("Duplicate Rows", int(df.duplicated().sum()))

    # ---------------------------------------------------------
    # Missing Values
    # ---------------------------------------------------------
    st.subheader("🔍 Missing Value Analysis")

    missing = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Feature": missing.index,
        "Missing Values": missing.values
    })

    missing_df = missing_df[missing_df["Missing Values"] > 0]

    if missing_df.empty:
        st.success("No missing values found.")
    else:
        st.dataframe(missing_df, width="stretch")

    # ---------------------------------------------------------
    # Remove Duplicates
    # ---------------------------------------------------------
    df_processed = df.copy()

    duplicate_count = df_processed.duplicated().sum()

    if duplicate_count > 0:
        df_processed = df_processed.drop_duplicates()

    st.subheader("🔄 Duplicate Handling")

    st.write(f"Duplicate rows removed: **{duplicate_count}**")

    # ---------------------------------------------------------
    # Separate Target
    # ---------------------------------------------------------
    target_column = "Exited"

    if target_column not in df_processed.columns:
        st.error("Target column 'Exited' was not found.")
        return

    X = df_processed.drop(columns=[target_column])
    y = df_processed[target_column]

    # Remove CustomerId because it is an identifier
    if "CustomerId" in X.columns:
        X = X.drop(columns=["CustomerId"])

    # ---------------------------------------------------------
    # Identify Columns
    # ---------------------------------------------------------
    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    st.subheader("🔢 Feature Identification")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Categorical Features**")
        st.write(categorical_features)

    with col2:
        st.write("**Numerical Features**")
        st.write(numerical_features)

    # ---------------------------------------------------------
    # Preprocessing Pipeline
    # ---------------------------------------------------------
    st.subheader("⚙️ Preprocessing")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            )
        ]
    )

    X_processed = preprocessor.fit_transform(X)

    # ---------------------------------------------------------
    # Real Feature Names
    # ---------------------------------------------------------
    feature_names = preprocessor.get_feature_names_out()

    # Remove pipeline prefixes
    clean_feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in feature_names
    ]

    X_processed_df = pd.DataFrame(
        X_processed,
        columns=clean_feature_names,
        index=X.index
    )

    # ---------------------------------------------------------
    # Results
    # ---------------------------------------------------------
    st.subheader("✅ Preprocessing Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Original Features",
            X.shape[1]
        )

    with col2:
        st.metric(
            "Processed Features",
            X_processed_df.shape[1]
        )

    with col3:
        st.metric(
            "Customers",
            X_processed_df.shape[0]
        )

    # ---------------------------------------------------------
    # Processed Feature Names
    # ---------------------------------------------------------
    st.subheader("🏷️ Processed Feature Names")

    feature_df = pd.DataFrame({
        "Feature": clean_feature_names
    })

    st.dataframe(
        feature_df,
        width="stretch"
    )

    # ---------------------------------------------------------
    # Processed Dataset Preview
    # ---------------------------------------------------------
    st.subheader("🔎 Processed Dataset Preview")

    st.dataframe(
        X_processed_df.head(20),
        width="stretch"
    )

    # ---------------------------------------------------------
    # Target Distribution
    # ---------------------------------------------------------
    st.subheader("🎯 Target Variable")

    target_distribution = pd.DataFrame({
        "Churn Status": ["Retained (0)", "Churned (1)"],
        "Customers": [
            int((y == 0).sum()),
            int((y == 1).sum())
        ]
    })

    st.dataframe(
        target_distribution,
        width="stretch"
    )

    st.success("Data preprocessing completed successfully.")

    return X_processed_df, y, preprocessor, clean_feature_names