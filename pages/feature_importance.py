import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils.data_loader import load_data
from utils.ml_pipeline import prepare_data

from sklearn.ensemble import RandomForestClassifier


def feature_importance_page():

    st.title("📊 Feature Importance")

    st.write(
        "This page shows which customer features have the greatest "
        "influence on churn prediction."
    )

    # =========================================================
    # Load data
    # =========================================================

    df = load_data()

    if df is None or df.empty:
        st.error("Dataset could not be loaded.")
        return

    try:

        # =====================================================
        # Use existing trained model if available
        # =====================================================

        model = st.session_state.get("feature_importance_model")
        feature_names = st.session_state.get("feature_names")

        if model is None or feature_names is None:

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

            # Train Random Forest correctly
            model = RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )

            model.fit(
                X_train,
                y_train
            )

            # Save for reuse
            st.session_state["feature_importance_model"] = model
            st.session_state["feature_names"] = feature_names
            st.session_state["preprocessor"] = preprocessor

        # =====================================================
        # Feature Importance
        # =====================================================

        if not hasattr(model, "feature_importances_"):
            st.error(
                "The selected model does not support feature importance."
            )
            return

        importances = model.feature_importances_

        if len(importances) != len(feature_names):
            st.error(
                "Feature names and feature importance values do not match."
            )
            return

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).reset_index(drop=True)

        # =====================================================
        # Top Feature
        # =====================================================

        top_feature = importance_df.iloc[0]

        st.success(
            f"Most important feature: **{top_feature['Feature']}** "
            f"({top_feature['Importance']:.4f})"
        )

        # =====================================================
        # Metrics
        # =====================================================

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Features",
                len(importance_df)
            )

        with col2:
            st.metric(
                "Top Feature",
                top_feature["Feature"]
            )

        with col3:
            st.metric(
                "Top Importance",
                f"{top_feature['Importance']:.4f}"
            )

        # =====================================================
        # Top 15 Features
        # =====================================================

        st.subheader("🏆 Top 15 Features")

        top_15 = importance_df.head(15).sort_values(
            "Importance",
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.barh(
            top_15["Feature"],
            top_15["Importance"]
        )

        ax.set_xlabel("Feature Importance")
        ax.set_ylabel("Feature")
        ax.set_title("Top 15 Customer Churn Features")

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # =====================================================
        # Complete Feature Importance Table
        # =====================================================

        st.subheader("📋 Complete Feature Importance")

        display_df = importance_df.copy()

        display_df["Importance"] = display_df[
            "Importance"
        ].round(6)

        st.dataframe(
            display_df,
            width="stretch"
        )

        # =====================================================
        # Interpretation
        # =====================================================

        st.subheader("💡 Interpretation")

        st.write(
            f"**{top_feature['Feature']}** is the most influential "
            "feature in the Random Forest churn model."
        )

        st.write(
            "Features with higher importance contribute more strongly "
            "to the model's decision-making process."
        )

        st.info(
            "Feature importance indicates model influence; it does not "
            "necessarily mean that the feature directly causes churn."
        )

    except Exception as e:

        st.error(
            f"Feature Importance could not be generated: {e}"
        )