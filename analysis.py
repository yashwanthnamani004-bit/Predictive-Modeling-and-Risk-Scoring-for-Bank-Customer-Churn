from utils.data_loader import load_data


def dataset_summary():
    df = load_data()

    print("=" * 60)
    print("PREDICTIVE MODELING AND RISK SCORING FOR BANK CUSTOMER CHURN")
    print("=" * 60)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nStatistical Summary:")
    print(df.describe())


if __name__ == "__main__":
    dataset_summary()
from pages.exploratory_analysis import exploratory_analysis

exploratory_analysis()
from utils.preprocessing_utils import preprocess_data

df = load_data()

X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(df)

print("\nPreprocessing Completed Successfully")

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nFeature Names:")
print(feature_names.tolist())
from pages.model_training import train_models

results = train_models(
    X_train,
    X_test,
    y_train,
    y_test
)

print("\nMODEL COMPARISON")
print(results)

print("\nBest model saved in models folder.")
from utils.model_utils import load_model
from pages.model_evaluation import evaluate_model

best_model = load_model()

evaluate_model(
    best_model,
    X_test,
    y_test
)