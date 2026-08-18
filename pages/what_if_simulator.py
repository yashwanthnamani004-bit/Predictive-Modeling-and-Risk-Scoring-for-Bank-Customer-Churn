import streamlit as st
import pandas as pd

from utils.data_loader import load_data
from utils.ml_pipeline import prepare_data

from sklearn.ensemble import RandomForestClassifier


def what_if_simulator_page():

    st.title("🔮 What-if Customer Simulator")

    st.write(
        "Change customer attributes and simulate the predicted churn risk."
    )

    # =========================================================
    # Load Dataset
    # =========================================================

    df = load_data()

    if df is None or df.empty:
        st.error("Dataset could not be loaded.")
        return

    # =========================================================
    # Prepare model and preprocessing
    # =========================================================

    if (
        "whatif_model" not in st.session_state
        or "whatif_preprocessor" not in st.session_state
    ):

        try:

            (
                X_train,
                X_test,
                y_train,
                y_test,
                preprocessor,
                feature_names,
                X,
                y
            ) = prepare_data(df)

            # Train one reliable model for simulation
            model = RandomForestClassifier(
                n_estimators=200,
                random_state=42
            )

            model.fit(
                X_train,
                y_train
            )

            # Store everything
            st.session_state["whatif_model"] = model
            st.session_state["whatif_preprocessor"] = preprocessor
            st.session_state["whatif_feature_names"] = feature_names

        except Exception as e:

            st.error(
                f"Unable to prepare the What-if Simulator: {e}"
            )

            return

    # Retrieve stored objects
    model = st.session_state["whatif_model"]
    preprocessor = st.session_state["whatif_preprocessor"]

    # =========================================================
    # Customer Input
    # =========================================================

    st.subheader("👤 Customer Information")

    col1, col2 = st.columns(2)

    with col1:

        credit_score = st.slider(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=650
        )

        age = st.slider(
            "Age",
            min_value=18,
            max_value=100,
            value=40
        )

        tenure = st.slider(
            "Tenure",
            min_value=0,
            max_value=10,
            value=5
        )

        balance = st.number_input(
            "Balance",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

    with col2:

        geography = st.selectbox(
            "Geography",
            sorted(
                df["Geography"].dropna().unique().tolist()
            )
            if "Geography" in df.columns
            else ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            sorted(
                df["Gender"].dropna().unique().tolist()
            )
            if "Gender" in df.columns
            else ["Female", "Male"]
        )

        num_products = st.slider(
            "Number of Products",
            min_value=1,
            max_value=4,
            value=1
        )

        has_credit_card = st.selectbox(
            "Has Credit Card",
            ["Yes", "No"]
        )

        is_active = st.selectbox(
            "Is Active Member",
            ["Yes", "No"]
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

        year = st.number_input(
            "Year",
            min_value=1900,
            max_value=2100,
            value=2026
        )

    # =========================================================
    # Convert inputs
    # =========================================================

    has_credit_card_value = (
        1 if has_credit_card == "Yes" else 0
    )

    is_active_value = (
        1 if is_active == "Yes" else 0
    )

    # =========================================================
    # Create customer dataframe
    # =========================================================

    customer = pd.DataFrame({
        "Year": [year],
        "CreditScore": [credit_score],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_products],
        "HasCrCard": [has_credit_card_value],
        "IsActiveMember": [is_active_value],
        "EstimatedSalary": [estimated_salary],
        "Geography": [geography],
        "Gender": [gender]
    })

    # =========================================================
    # Simulation
    # =========================================================

    st.divider()

    if st.button(
        "🔮 Simulate Churn Risk",
        type="primary",
        width="stretch"
    ):

        try:

            # IMPORTANT:
            # Apply the SAME feature engineering used during training
            from utils.ml_pipeline import create_features

            customer_engineered = create_features(
                customer
            )

            # Apply SAME preprocessing
            customer_processed = preprocessor.transform(
                customer_engineered
            )

            # Prediction
            prediction = model.predict(
                customer_processed
            )[0]

            probability = model.predict_proba(
                customer_processed
            )[0][1]

            risk_percentage = probability * 100

            # =================================================
            # Result
            # =================================================

            st.subheader("📊 Simulation Result")

            if risk_percentage >= 70:

                st.error(
                    f"🔴 High Churn Risk: {risk_percentage:.2f}%"
                )

                st.write(
                    "This customer has a high probability of leaving the bank."
                )

            elif risk_percentage >= 40:

                st.warning(
                    f"🟡 Medium Churn Risk: {risk_percentage:.2f}%"
                )

                st.write(
                    "This customer requires additional engagement."
                )

            else:

                st.success(
                    f"🟢 Low Churn Risk: {risk_percentage:.2f}%"
                )

                st.write(
                    "This customer is relatively likely to remain with the bank."
                )

            # =================================================
            # Metrics
            # =================================================

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Churn Probability",
                    f"{risk_percentage:.2f}%"
                )

            with col2:

                st.metric(
                    "Predicted Status",
                    "Churn" if prediction == 1
                    else "Retained"
                )

            # =================================================
            # Recommendations
            # =================================================

            st.subheader("💡 Recommended Actions")

            if risk_percentage >= 70:

                st.write(
                    "• Offer a personalized retention incentive."
                )

                st.write(
                    "• Contact the customer proactively."
                )

                st.write(
                    "• Review product satisfaction and engagement."
                )

            elif risk_percentage >= 40:

                st.write(
                    "• Increase customer engagement."
                )

                st.write(
                    "• Recommend suitable banking products."
                )

                st.write(
                    "• Monitor customer activity."
                )

            else:

                st.write(
                    "• Continue regular engagement."
                )

                st.write(
                    "• Consider cross-selling relevant products."
                )

        except Exception as e:

            st.error(
                f"Simulation failed: {e}"
            )