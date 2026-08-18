import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd


def probability_distribution_page():

    st.title("📊 Churn Probability Distribution")

    st.write(
        "Analyze the predicted churn probability of customers "
        "using the trained machine learning models."
    )

    # =====================================================
    # CHECK MODEL TRAINING
    # =====================================================

    if "models" not in st.session_state:

        st.warning(
            "Please go to the Model Training page first "
            "and train the models."
        )
        return

    models = st.session_state["models"]

    if not models:
        st.error("No trained models found.")
        return

    # =====================================================
    # GET TEST DATA
    # =====================================================

    if "X_test" not in st.session_state:
        st.error("X_test is not available.")
        return

    if "y_test" not in st.session_state:
        st.error("y_test is not available.")
        return

    X_test = st.session_state["X_test"]
    y_test = st.session_state["y_test"]

    # =====================================================
    # MODEL SELECTION
    # =====================================================

    selected_model = st.selectbox(
        "Select Model",
        list(models.keys())
    )

    model = models[selected_model]

    # =====================================================
    # CALCULATE PROBABILITIES
    # =====================================================

    try:

        probabilities = model.predict_proba(X_test)[:, 1]

        predictions = model.predict(X_test)

    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )

        return

    # =====================================================
    # CREATE DATAFRAME
    # =====================================================

    probability_df = pd.DataFrame({
        "Actual Churn": y_test.values,
        "Predicted Churn": predictions,
        "Churn Probability": probabilities
    })

    # =====================================================
    # KPI SECTION
    # =====================================================

    st.subheader("📌 Risk Summary")

    total_customers = len(probabilities)

    average_probability = probabilities.mean()

    high_risk_count = (probabilities >= 0.60).sum()

    low_risk_count = (probabilities < 0.30).sum()

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Customers",
            total_customers
        )

    with col2:

        st.metric(
            "Average Churn Probability",
            f"{average_probability * 100:.2f}%"
        )

    with col3:

        st.metric(
            "High Risk Customers",
            high_risk_count
        )

    with col4:

        st.metric(
            "Low Risk Customers",
            low_risk_count
        )

    st.divider()

    # =====================================================
    # PROBABILITY HISTOGRAM
    # =====================================================

    st.subheader("📈 Churn Probability Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        probabilities,
        bins=20,
        edgecolor="black"
    )

    ax.set_xlabel("Churn Probability")

    ax.set_ylabel("Number of Customers")

    ax.set_title(
        f"Churn Probability Distribution - {selected_model}"
    )

    ax.set_xlim(0, 1)

    st.pyplot(fig)

    plt.close(fig)

    # =====================================================
    # RISK CATEGORIES
    # =====================================================

    st.subheader("🚦 Customer Risk Categories")

    risk_categories = pd.cut(
        probabilities,
        bins=[-0.01, 0.30, 0.60, 1.00],
        labels=[
            "Low Risk",
            "Medium Risk",
            "High Risk"
        ]
    )

    risk_counts = risk_categories.value_counts()

    risk_counts = risk_counts.reindex(
        [
            "Low Risk",
            "Medium Risk",
            "High Risk"
        ],
        fill_value=0
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.success(
            f"🟢 Low Risk\n\n"
            f"{risk_counts['Low Risk']} customers"
        )

    with col2:

        st.warning(
            f"🟡 Medium Risk\n\n"
            f"{risk_counts['Medium Risk']} customers"
        )

    with col3:

        st.error(
            f"🔴 High Risk\n\n"
            f"{risk_counts['High Risk']} customers"
        )

    # =====================================================
    # RISK DISTRIBUTION CHART
    # =====================================================

    st.subheader("📊 Risk Category Distribution")

    fig2, ax2 = plt.subplots(figsize=(8, 5))

    ax2.bar(
        risk_counts.index.astype(str),
        risk_counts.values
    )

    ax2.set_xlabel("Risk Category")

    ax2.set_ylabel("Number of Customers")

    ax2.set_title(
        "Customer Risk Distribution"
    )

    st.pyplot(fig2)

    plt.close(fig2)

    # =====================================================
    # CUSTOMER PROBABILITY TABLE
    # =====================================================

    st.subheader("📋 Customer Churn Probability")

    display_df = probability_df.copy()

    display_df["Churn Probability"] = (
        display_df["Churn Probability"] * 100
    ).round(2)

    display_df.rename(
        columns={
            "Churn Probability":
            "Churn Probability (%)"
        },
        inplace=True
    )

    st.dataframe(
        display_df,
        width= "stretch",
        hide_index=True
    )