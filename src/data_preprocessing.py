import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load the employee dataset from a CSV file.
    """
    df = pd.read_csv(file_path)
    return df


def split_features_target(df: pd.DataFrame):
    """
    Separate features and target variable.
    """
    df = df.drop(columns=["employee_id"])

    X = df.drop("enrolled", axis=1)
    y = df["enrolled"]

    return X, y


def build_preprocessor(numerical_features, categorical_features):
    """
    Build a ColumnTransformer preprocessing pipeline.
    """

    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def train_test_data(X, y, test_size=0.2, random_state=42):
    """
    Split dataset into train and test sets.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )