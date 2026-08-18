import streamlit as st

from utils.data_loader import load_data
from utils.ml_pipeline import prepare_data

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import accuracy_score


def model_training_page():

    st.title("🤖 Model Training")

    df = load_data()

    if df is None or df.empty:
        st.error("Dataset could not be loaded.")
        return

    try:

        # =====================================================
        # CORRECT DATA FLOW
        # =====================================================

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

        st.success("Data preprocessing and feature engineering completed.")

        # =====================================================
        # Store in session state
        # =====================================================

        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test
        st.session_state["y_train"] = y_train
        st.session_state["y_test"] = y_test

        st.session_state["preprocessor"] = preprocessor
        st.session_state["feature_names"] = feature_names

        st.session_state["X"] = X
        st.session_state["y"] = y

        # =====================================================
        # Model Training
        # =====================================================

        models = {

            "Logistic Regression":
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                ),

            "Decision Tree":
                DecisionTreeClassifier(
                    random_state=42
                ),

            "Random Forest":
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42
                ),

            "Gradient Boosting":
                GradientBoostingClassifier(
                    random_state=42
                )
        }

        results = {}

        trained_models = {}

        for name, model in models.items():

            try:

                # IMPORTANT:
                # Models receive processed X,
                # NOT the ColumnTransformer.

                model.fit(
                    X_train,
                    y_train
                )

                predictions = model.predict(
                    X_test
                )

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                results[name] = accuracy
                trained_models[name] = model

            except Exception as e:

                st.error(
                    f"{name} could not be trained: {e}"
                )

        # =====================================================
        # Store trained models
        # =====================================================

        st.session_state["models"] = trained_models

        # =====================================================
        # Results
        # =====================================================

        st.subheader("📊 Model Performance")

        for name, accuracy in results.items():

            st.metric(
                name,
                f"{accuracy * 100:.2f}%"
            )

        st.success(
            "All available models trained successfully."
        )

    except Exception as e:

        st.error(
            f"Model training failed: {e}"
        )