import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(df):

    # Remove unnecessary columns
    df = df.drop(["CustomerId", "Surname"], axis=1)

    # Feature Engineering
    df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)

    df["ProductDensity"] = df["NumOfProducts"] / (df["Age"] + 1)

    df["EngagementProduct"] = (
        df["IsActiveMember"] * df["NumOfProducts"]
    )

    df["AgeTenure"] = (
        df["Age"] * df["Tenure"]
    )

    # One-Hot Encoding
    df = pd.get_dummies(
        df,
        columns=["Geography", "Gender"],
        drop_first=True
    )

    # Features and Target
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        X.columns
    )