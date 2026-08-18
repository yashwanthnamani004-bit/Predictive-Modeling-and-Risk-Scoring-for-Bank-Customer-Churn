import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


TARGET = "Exited"


def create_features(df):
    """
    Feature engineering used by BOTH training and prediction.
    """

    df = df.copy()

    # Remove identifier columns
    columns_to_drop = [
        "RowNumber",
        "CustomerId"
    ]

    for col in columns_to_drop:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    # Surname is not useful for prediction
    if "Surname" in df.columns:
        df.drop(columns=["Surname"], inplace=True)

    # Age group
    if "Age" in df.columns:
        df["AgeGroup"] = pd.cut(
            df["Age"],
            bins=[0, 25, 35, 45, 55, 100],
            labels=[
                "Young",
                "Adult",
                "Middle Age",
                "Senior",
                "Very Senior"
            ]
        ).astype(str)

    # Balance category
    if "Balance" in df.columns:
        df["BalanceCategory"] = pd.cut(
            df["Balance"],
            bins=[-1, 0, 50000, 100000, 150000, np.inf],
            labels=[
                "Zero Balance",
                "Low Balance",
                "Medium Balance",
                "High Balance",
                "Very High Balance"
            ]
        ).astype(str)

    # Credit score category
    if "CreditScore" in df.columns:
        df["CreditScoreCategory"] = pd.cut(
            df["CreditScore"],
            bins=[0, 579, 669, 739, 799, 900],
            labels=[
                "Poor",
                "Fair",
                "Good",
                "Very Good",
                "Excellent"
            ]
        ).astype(str)

    # Product utilization
    if "NumOfProducts" in df.columns:
        df["ProductUtilization"] = np.where(
            df["NumOfProducts"] == 1,
            "Low",
            np.where(
                df["NumOfProducts"] == 2,
                "Medium",
                "High"
            )
        )

    # Multiple products
    if "NumOfProducts" in df.columns:
        df["MultipleProducts"] = (
            df["NumOfProducts"] > 1
        ).astype(int)

    # Engagement score
    if (
        "IsActiveMember" in df.columns
        and "HasCrCard" in df.columns
    ):
        df["EngagementScore"] = (
            df["IsActiveMember"]
            + df["HasCrCard"]
        )

    # Relationship strength
    relationship_columns = []

    for col in [
        "IsActiveMember",
        "HasCrCard",
        "MultipleProducts"
    ]:
        if col in df.columns:
            relationship_columns.append(col)

    if relationship_columns:
        df["RelationshipStrength"] = (
            df[relationship_columns].sum(axis=1)
        )

    # Balance / salary ratio
    if (
        "Balance" in df.columns
        and "EstimatedSalary" in df.columns
    ):
        df["BalanceSalaryRatio"] = (
            df["Balance"]
            / (df["EstimatedSalary"] + 1)
        )

    # Financial strength
    if (
        "Balance" in df.columns
        and "EstimatedSalary" in df.columns
    ):
        df["FinancialStrength"] = (
            df["Balance"]
            + df["EstimatedSalary"]
        )

    return df


def prepare_data(df):

    # ---------------------------------------------------------
    # Feature Engineering
    # ---------------------------------------------------------
    df = create_features(df)

    # ---------------------------------------------------------
    # Separate target
    # ---------------------------------------------------------
    if TARGET not in df.columns:
        raise ValueError(
            "Target column 'Exited' not found."
        )

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    # ---------------------------------------------------------
    # Identify columns
    # ---------------------------------------------------------
    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # ---------------------------------------------------------
    # Preprocessor
    # ---------------------------------------------------------
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            )
        ],
        remainder="drop"
    )

    # ---------------------------------------------------------
    # Train / Test Split
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # ---------------------------------------------------------
    # FIT ONLY ON TRAINING DATA
    # ---------------------------------------------------------
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data
    X_test_processed = preprocessor.transform(X_test)

    # ---------------------------------------------------------
    # Real feature names
    # ---------------------------------------------------------
    feature_names = (
        preprocessor
        .get_feature_names_out()
        .tolist()
    )

    # Clean names
    feature_names = [
        name
        .replace("num__", "")
        .replace("cat__", "")
        for name in feature_names
    ]

    # Convert to DataFrame
    X_train_processed = pd.DataFrame(
        X_train_processed,
        columns=feature_names,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        X_test_processed,
        columns=feature_names,
        index=X_test.index
    )

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor,
        feature_names,
        X,
        y
    )