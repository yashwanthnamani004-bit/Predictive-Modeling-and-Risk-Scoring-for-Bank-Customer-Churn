import streamlit as st
from utils.data_loader import load_data

def dataset_page():
    df = load_data()
    
    st.title("📋 Dataset Overview")

    st.subheader("Dataset Shape")
    st.write(f"Rows: {df.shape[0]}")
    st.write(f"Columns: {df.shape[1]}")

    st.subheader("Columns")
    st.write(df.columns.tolist())

    st.subheader("Data Types")
    st.dataframe(df.dtypes.astype(str).reset_index().rename(
        columns={"index": "Column", 0: "Data Type"}
    ))

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum().reset_index().rename(
        columns={"index": "Column", 0: "Missing Values"}
    ))

    st.subheader("First 5 Rows")
    st.dataframe(df.head())