import pandas as pd

DATA_PATH = "European_Bank.csv"


def load_data():
    """
    Load the Predictive Modeling and Risk
Scoring for Bank Customer Churn dataset.
    """
    df = pd.read_csv(DATA_PATH)
    return df