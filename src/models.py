from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_models():
    """
    Returns a dictionary of models for comparison.
    """

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
        ),

        "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="logloss"
        ),
    }

    return models