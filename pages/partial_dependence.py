import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.inspection import PartialDependenceDisplay


def partial_dependence_page():

    st.title("📈 Partial Dependence Analysis")

    st.write(
        "Partial Dependence Plots show how individual features "
        "influence the predicted probability of customer churn."
    )

    # =====================================================
    # CHECK TRAINED MODELS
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
    # GET TRAINING DATA
    # =====================================================

    if "X_train" not in st.session_state:
        st.error("Training data is not available.")
        return

    X_train = st.session_state["X_train"]

    # =====================================================
    # GET FEATURE NAMES
    # =====================================================

    feature_names = st.session_state.get("feature_names")

    if feature_names is None:
        st.error("Feature names are not available.")
        return

    feature_names = list(feature_names)

    # =====================================================
    # CHECK FEATURE COUNT
    # =====================================================

    if X_train.shape[1] != len(feature_names):

        st.warning(
            "The number of feature names does not match "
            "the number of processed features."
        )

        feature_names = [
            f"Feature {i + 1}"
            for i in range(X_train.shape[1])
        ]

    # =====================================================
    # SELECT MODEL
    # =====================================================

    selected_model = st.selectbox(
        "Select Model",
        list(models.keys())
    )

    model = models[selected_model]

    st.divider()

    # =====================================================
    # SELECT FEATURES
    # =====================================================

    selected_features = st.multiselect(
        "Select Features for Partial Dependence",
        feature_names,
        default=feature_names[:2]
    )

    if not selected_features:
        st.info(
            "Please select at least one feature."
        )
        return

    # Convert feature names to column indexes

    feature_indices = [
        feature_names.index(feature)
        for feature in selected_features
    ]

    # =====================================================
    # GENERATE PDP
    # =====================================================

    st.subheader("📊 Partial Dependence Plot")

    try:

        fig, ax = plt.subplots(
            figsize=(12, 5 * len(feature_indices))
        )

        PartialDependenceDisplay.from_estimator(
            model,
            X_train,
            features=feature_indices,
            feature_names=feature_names,
            response_method="predict_proba",
            target=1,
            ax=ax
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    except Exception as e:

        st.error(
            f"Unable to generate Partial Dependence Plot: {e}"
        )

    # =====================================================
    # INTERPRETATION
    # =====================================================

    st.subheader("💡 Interpretation")

    st.info(
        """
        **How to read the PDP:**

        • The X-axis represents the selected feature value.

        • The Y-axis represents the model's predicted churn probability.

        • An upward trend means increasing the feature tends
          to increase predicted churn risk.

        • A downward trend means increasing the feature tends
          to decrease predicted churn risk.

        • A relatively flat line means the feature has limited
          effect on the model's prediction over that range.
        """
    )

    # =====================================================
    # FEATURE INFORMATION
    # =====================================================

    st.subheader("📋 Selected Features")

    feature_info = pd.DataFrame({
        "Feature": selected_features,
        "Feature Index": feature_indices
    })

    st.dataframe(
        feature_info,
        width= "stretch",
        hide_index=True
    )