import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils.data_loader import load_data
from utils.ml_pipeline import prepare_data

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)


def model_evaluation_page():

    st.title("📊 Model Evaluation")

    st.write(
        "Evaluate the performance of machine learning models "
        "using accuracy, precision, recall, F1-score and ROC-AUC."
    )

    # =========================================================
    # Load Dataset
    # =========================================================

    df = load_data()

    if df is None or df.empty:
        st.error("Dataset could not be loaded.")
        return

    try:

        # =====================================================
        # Prepare data using SAME pipeline as model training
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

        # Save for other pages
        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test
        st.session_state["y_train"] = y_train
        st.session_state["y_test"] = y_test
        st.session_state["preprocessor"] = preprocessor
        st.session_state["feature_names"] = feature_names

        # =====================================================
        # Models
        # =====================================================

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                random_state=42
            )
        }

        evaluation_results = {}
        predictions = {}
        probabilities = {}

        # =====================================================
        # Train and Evaluate
        # =====================================================

        for name, model in models.items():

            try:

                # IMPORTANT:
                # Use processed X_train and X_test.
                # Never pass the ColumnTransformer here.

                model.fit(
                    X_train,
                    y_train
                )

                y_pred = model.predict(
                    X_test
                )

                y_prob = model.predict_proba(
                    X_test
                )[:, 1]

                accuracy = accuracy_score(
                    y_test,
                    y_pred
                )

                precision = precision_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )

                roc_auc = roc_auc_score(
                    y_test,
                    y_prob
                )

                evaluation_results[name] = {
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1 Score": f1,
                    "ROC-AUC": roc_auc
                }

                predictions[name] = y_pred
                probabilities[name] = y_prob

                # Save trained model
                st.session_state[
                    f"model_{name}"
                ] = model

            except Exception as e:

                st.error(
                    f"{name} could not be evaluated: {e}"
                )

        # =====================================================
        # Check results
        # =====================================================

        if not evaluation_results:

            st.error(
                "No models could be evaluated."
            )

            return

        # =====================================================
        # Performance Table
        # =====================================================

        st.subheader("📈 Model Performance Comparison")

        results_df = pd.DataFrame(
            evaluation_results
        ).T

        results_df = results_df.round(4)

        st.dataframe(
            results_df,
            width="stretch"
        )

        # =====================================================
        # Best Model
        # =====================================================

        best_model_name = results_df[
            "ROC-AUC"
        ].idxmax()

        best_score = results_df.loc[
            best_model_name,
            "ROC-AUC"
        ]

        st.success(
            f"🏆 Best Model: **{best_model_name}** "
            f"with ROC-AUC = **{best_score:.4f}**"
        )

        st.session_state[
            "best_model_name"
        ] = best_model_name

        # =====================================================
        # Metric Charts
        # =====================================================

        st.subheader("📊 Model Metrics")

        metric_to_plot = st.selectbox(
            "Select Metric",
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC"
            ]
        )

        metric_values = results_df[
            metric_to_plot
        ].sort_values()

        st.bar_chart(
            metric_values,
            width="stretch"
        )

        # =====================================================
        # Confusion Matrix
        # =====================================================

        st.subheader("🔲 Confusion Matrix")

        selected_model = st.selectbox(
            "Select Model",
            list(predictions.keys())
        )

        cm = confusion_matrix(
            y_test,
            predictions[selected_model]
        )

        fig, ax = plt.subplots(
            figsize=(5, 4)
        )

        ax.imshow(cm)

        ax.set_title(
            f"{selected_model} - Confusion Matrix"
        )

        ax.set_xlabel(
            "Predicted Label"
        )

        ax.set_ylabel(
            "Actual Label"
        )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(
            ["Retained", "Churned"]
        )

        ax.set_yticklabels(
            ["Retained", "Churned"]
        )

        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    cm[i, j],
                    ha="center",
                    va="center"
                )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # =====================================================
        # Classification Report
        # =====================================================

        st.subheader("📋 Classification Report")

        report = classification_report(
            y_test,
            predictions[selected_model],
            target_names=[
                "Retained",
                "Churned"
            ],
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(
            report
        ).T.round(4)

        st.dataframe(
            report_df,
            width="stretch"
        )

        # =====================================================
        # ROC Curve
        # =====================================================

        st.subheader("📈 ROC Curve")

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        for name in probabilities:

            fpr, tpr, _ = roc_curve(
                y_test,
                probabilities[name]
            )

            auc_score = roc_auc_score(
                y_test,
                probabilities[name]
            )

            ax.plot(
                fpr,
                tpr,
                label=f"{name} (AUC={auc_score:.3f})"
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )

        ax.set_xlabel(
            "False Positive Rate"
        )

        ax.set_ylabel(
            "True Positive Rate"
        )

        ax.set_title(
            "ROC Curve Comparison"
        )

        ax.legend()

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.success(
            "Model evaluation completed successfully."
        )

    except Exception as e:

        st.error(
            f"Model evaluation failed: {e}"
        )