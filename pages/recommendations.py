import streamlit as st


def recommendation_page():

    st.title("💡 Business Recommendations")

    st.write(
        "Actionable recommendations based on customer churn "
        "risk, engagement, product utilization, and model insights."
    )

    st.divider()

    # =====================================================
    # EXECUTIVE SUMMARY
    # =====================================================

    st.subheader("📌 Executive Summary")

    st.info(
        """
        The predictive churn system helps the bank identify customers
        who are more likely to leave before churn occurs.

        Instead of applying the same retention strategy to every customer,
        the bank can prioritize high-risk customers and provide targeted
        engagement, product, and relationship-building actions.
        """
    )

    # =====================================================
    # 1. HIGH-RISK CUSTOMERS
    # =====================================================

    st.subheader("🔴 1. Prioritize High-Risk Customers")

    st.write(
        """
        Customers with high predicted churn probability should receive
        priority attention from the retention team.
        """
    )

    st.markdown(
        """
        **Recommended actions:**

        - Contact high-risk customers proactively.
        - Provide personalized retention offers.
        - Assign important customers to relationship managers.
        - Monitor changes in their churn probability.
        - Follow up after retention actions.
        """
    )

    # =====================================================
    # 2. CUSTOMER ENGAGEMENT
    # =====================================================

    st.subheader("🟡 2. Improve Customer Engagement")

    st.write(
        """
        Customers showing low engagement can be targeted with
        personalized communication and digital banking initiatives.
        """
    )

    st.markdown(
        """
        **Recommended actions:**

        - Send personalized banking communications.
        - Promote useful digital banking services.
        - Introduce relevant financial products.
        - Encourage regular account activity.
        - Monitor inactive customers.
        """
    )

    # =====================================================
    # 3. PRODUCT UTILIZATION
    # =====================================================

    st.subheader("🏦 3. Improve Product Utilization")

    st.write(
        """
        Product usage can be incorporated into retention strategies.
        Customers with limited product relationships may have fewer
        reasons to remain with the bank.
        """
    )

    st.markdown(
        """
        **Recommended actions:**

        - Identify customers using only one product.
        - Recommend suitable additional banking products.
        - Use cross-selling based on customer needs.
        - Avoid unnecessary product recommendations.
        - Measure whether product adoption improves retention.
        """
    )

    # =====================================================
    # 4. RELATIONSHIP STRENGTH
    # =====================================================

    st.subheader("🤝 4. Strengthen Customer Relationships")

    st.write(
        """
        Customers with weaker relationships with the bank should
        receive targeted relationship-building activities.
        """
    )

    st.markdown(
        """
        **Recommended actions:**

        - Provide personalized customer support.
        - Assign relationship managers to priority customers.
        - Conduct periodic customer satisfaction follow-ups.
        - Resolve complaints quickly.
        - Build long-term customer relationships.
        """
    )

    # =====================================================
    # 5. MODEL-BASED RETENTION
    # =====================================================

    st.subheader("🤖 5. Use Predictive Risk Scores")

    st.write(
        """
        The bank should use predicted churn probability as a decision
        support tool rather than relying only on historical churn.
        """
    )

    st.markdown(
        """
        **Recommended approach:**

        | Risk Level | Recommended Action |
        |---|---|
        | 🟢 Low Risk | Normal engagement |
        | 🟡 Medium Risk | Targeted engagement |
        | 🔴 High Risk | Immediate retention action |
        """
    )

    # =====================================================
    # 6. WHAT-IF ANALYSIS
    # =====================================================

    st.subheader("🔄 6. Use What-If Scenario Analysis")

    st.write(
        """
        The What-If Simulator can help retention teams understand
        how changes in customer characteristics or engagement-related
        factors may affect predicted churn risk.
        """
    )

    st.markdown(
        """
        **Recommended actions:**

        - Test possible retention scenarios.
        - Compare predicted risk before and after changes.
        - Identify potentially effective interventions.
        - Use simulations to support retention planning.
        """
    )

    # =====================================================
    # 7. MODEL MONITORING
    # =====================================================

    st.subheader("📊 7. Continuously Monitor Model Performance")

    st.write(
        """
        Churn behavior can change over time. Therefore, model
        performance should be reviewed periodically.
        """
    )

    st.markdown(
        """
        **Recommended metrics:**

        - Accuracy
        - Precision
        - Recall
        - F1-Score
        - ROC-AUC
        """
    )

    # =====================================================
    # 8. BUSINESS IMPACT
    # =====================================================

    st.subheader("📈 Expected Business Impact")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🎯 Targeted Retention",
            "High-Risk Customers"
        )

    with col2:
        st.metric(
            "🤝 Customer Engagement",
            "Personalized"
        )

    with col3:
        st.metric(
            "💰 Retention Strategy",
            "Data-Driven"
        )

    # =====================================================
    # FINAL RECOMMENDATION
    # =====================================================

    st.divider()

    st.subheader("🏆 Final Recommendation")

    st.success(
        """
        The bank should adopt a proactive, risk-based retention strategy.

        Customers identified with higher churn probability should be
        prioritized for personalized engagement and retention actions,
        while lower-risk customers can continue through normal
        relationship management programs.

        Predictive risk scores, model explainability, and What-If
        analysis should be used together to support informed
        retention decisions.
        """
    )