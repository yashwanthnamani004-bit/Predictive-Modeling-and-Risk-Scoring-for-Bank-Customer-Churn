import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import shap



def shap_analysis_page():

    st.title("🔍 SHAP Model Explainability")

    st.write(
        "SHAP analysis explains which features have the greatest "
        "impact on customer churn predictions."
    )

    # =====================================================
    # CHECK MODEL TRAINING
    # =====================================================

    if "models" not in st.session_state:

        st.warning(
            "Please open the Model Training page first "
            "and train the models."
        )
        return

    models = st.session_state["models"]

    if not models:
        st.error("No trained models are available.")
        return

    # =====================================================
    # GET TEST DATA
    # =====================================================

    if "X_test" not in st.session_state:
        st.error("X_test is not available.")
        return

    X_test = st.session_state["X_test"]

    # =====================================================
    # GET FEATURE NAMES
    # =====================================================

    feature_names = st.session_state.get("feature_names")

    if feature_names is None:
        st.error("Feature names are not available.")
        return

    # Convert feature names to list
    feature_names = list(feature_names)

    # =====================================================
    # SELECT MODEL
    # =====================================================

    selected_model = st.selectbox(
        "Select Model for SHAP Analysis",
        list(models.keys())
    )

    model = models[selected_model]

    st.divider()

    # =====================================================
    # LIMIT DATA FOR PERFORMANCE
    # =====================================================

    max_samples = min(500, X_test.shape[0])

    X_sample = X_test[:max_samples]

    # =====================================================
    # CALCULATE SHAP VALUES
    # =====================================================

    try:

        if selected_model in [
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting"
        ]:

            explainer = shap.TreeExplainer(model)

            shap_values = explainer.shap_values(
                X_sample
            )

            # Binary classification
            if isinstance(shap_values, list):

                shap_values = shap_values[1]

            elif len(shap_values.shape) == 3:

                shap_values = shap_values[:, :, 1]

        elif selected_model == "Logistic Regression":

            explainer = shap.LinearExplainer(
                model,
                X_sample
            )

            shap_values = explainer.shap_values(
                X_sample
            )

            if isinstance(shap_values, list):

                shap_values = shap_values[0]

        else:

            st.error(
                "SHAP explanation is not supported for this model."
            )
            return

    except Exception as e:

        st.error(
            f"SHAP calculation failed: {e}"
        )

        st.exception(e)

        return

    # =====================================================
    # CREATE SHAP DATAFRAME
    # =====================================================

    try:

        shap_df = pd.DataFrame(
            shap_values,
            columns=feature_names
        )

    except Exception:

        # Fallback if feature count differs
        feature_count = shap_values.shape[1]

        shap_df = pd.DataFrame(
            shap_values,
            columns=[
                f"Feature {i + 1}"
                for i in range(feature_count)
            ]
        )

    # =====================================================
    # FEATURE IMPORTANCE
    # =====================================================

    mean_abs_shap = (
        shap_df.abs()
        .mean()
        .sort_values(ascending=False)
    )

    importance_df = pd.DataFrame({
        "Feature": mean_abs_shap.index,
        "Mean |SHAP Value|": mean_abs_shap.values
    })

    # =====================================================
    # TOP FEATURES
    # =====================================================

    st.subheader("📊 Top Churn Drivers")

    st.dataframe(
        importance_df.head(10),
        width= "stretch",
        hide_index=True
    )

    # =====================================================
    # BAR CHART
    # =====================================================

    st.subheader("📈 SHAP Feature Importance")

    top_features = mean_abs_shap.head(10).sort_values()

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        top_features.index,
        top_features.values
    )

    ax.set_xlabel(
        "Mean Absolute SHAP Value"
    )

    ax.set_ylabel("Feature")

    ax.set_title(
        f"Top Churn Drivers - {selected_model}"
    )

    st.pyplot(fig)

    plt.close(fig)

    # =====================================================
    # SHAP SUMMARY PLOT
    # =====================================================

    st.subheader("🎯 SHAP Summary Plot")

    try:

        fig2 = plt.figure()

        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=feature_names,
            show=False
        )

        st.pyplot(
            fig2,
            clear_figure=True
        )

        plt.close(fig2)

    except Exception as e:

        st.warning(
            f"Summary plot could not be generated: {e}"
        )

    # =====================================================
    # EXPLANATION
    # =====================================================

    st.subheader("💡 How to Interpret SHAP")

    st.info(
        """
        **SHAP values explain the contribution of each feature
        to a model prediction.**

        • Higher absolute SHAP value → stronger influence on prediction.

        • Positive SHAP value → pushes the prediction toward churn.

        • Negative SHAP value → pushes the prediction toward customer retention.

        • Features near zero → relatively small contribution.
        """
    )