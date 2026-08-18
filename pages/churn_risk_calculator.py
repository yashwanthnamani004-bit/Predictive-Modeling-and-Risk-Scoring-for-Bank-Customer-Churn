import streamlit as st
from utils.data_loader import load_data


def churn_risk_calculator_page():
    df = load_data
    st.title("🎯 Churn Risk Calculator")
    st.write(
        "Enter customer details below to estimate the customer's churn risk."
    )

    # -----------------------------
    # Customer Inputs
    # -----------------------------
    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=650,
            step=1
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=40,
            step=1
        )

        tenure = st.number_input(
            "Tenure (Years)",
            min_value=0,
            max_value=10,
            value=5,
            step=1
        )

        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

    with col2:
        num_products = st.selectbox(
            "Number of Products",
            [1, 2, 3, 4],
            index=0
        )

        has_credit_card = st.selectbox(
            "Has Credit Card?",
            ["Yes", "No"]
        )

        is_active = st.selectbox(
            "Active Member?",
            ["Yes", "No"]
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

    # -----------------------------
    # Calculate Risk
    # -----------------------------
    if st.button("🔍 Calculate Churn Risk", use_container_width=True):

        risk_score = 0

        # Credit Score
        if credit_score < 500:
            risk_score += 25
        elif credit_score < 600:
            risk_score += 15
        elif credit_score < 700:
            risk_score += 5

        # Age
        if age > 60:
            risk_score += 10
        elif age > 50:
            risk_score += 5

        # Tenure
        if tenure <= 2:
            risk_score += 15
        elif tenure <= 4:
            risk_score += 8

        # Products
        if num_products == 1:
            risk_score += 15
        elif num_products >= 3:
            risk_score += 10

        # Credit Card
        if has_credit_card == "No":
            risk_score += 5

        # Active Member
        if is_active == "No":
            risk_score += 20

        # Balance
        if balance == 0:
            risk_score += 10

        # Limit score
        risk_score = min(risk_score, 100)

        # -----------------------------
        # Risk Category
        # -----------------------------
        if risk_score >= 60:
            risk_category = "HIGH RISK"
            recommendation = (
                "Immediate retention action is recommended. "
                "Contact the customer and provide personalized offers."
            )

        elif risk_score >= 30:
            risk_category = "MEDIUM RISK"
            recommendation = (
                "Monitor this customer closely and consider targeted "
                "engagement campaigns."
            )

        else:
            risk_category = "LOW RISK"
            recommendation = (
                "Customer appears relatively stable. "
                "Continue regular engagement."
            )

        # -----------------------------
        # Results
        # -----------------------------
        st.divider()
        st.subheader("Churn Risk Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Risk Score",
                f"{risk_score}/100"
            )

        with col2:
            st.metric(
                "Risk Category",
                risk_category
            )

        # Progress bar
        st.progress(risk_score / 100)

        # Risk message
        if risk_category == "HIGH RISK":
            st.error(
                f"⚠️ **{risk_category}**\n\n"
                f"The customer has a churn risk score of **{risk_score}/100**."
            )

        elif risk_category == "MEDIUM RISK":
            st.warning(
                f"⚠️ **{risk_category}**\n\n"
                f"The customer has a churn risk score of **{risk_score}/100**."
            )

        else:
            st.success(
                f"✅ **{risk_category}**\n\n"
                f"The customer has a churn risk score of **{risk_score}/100**."
            )

        # -----------------------------
        # Recommendation
        # -----------------------------
        st.subheader("💡 Recommended Action")
        st.info(recommendation)

        # -----------------------------
        # Risk Factors
        # -----------------------------
        st.subheader("📊 Risk Factors")

        factors = []

        if credit_score < 600:
            factors.append("Low credit score")

        if age > 50:
            factors.append("Older customer segment")

        if tenure <= 2:
            factors.append("Short customer tenure")

        if num_products == 1:
            factors.append("Only one product is being used")

        if has_credit_card == "No":
            factors.append("No credit card")

        if is_active == "No":
            factors.append("Customer is inactive")

        if balance == 0:
            factors.append("Zero account balance")

        if factors:
            for factor in factors:
                st.write(f"• {factor}")
        else:
            st.write("✅ No major risk factors identified.")


# -------------------------------------------------
# Run page independently
# -------------------------------------------------
if __name__ == "__main__":
    churn_risk_calculator_page()