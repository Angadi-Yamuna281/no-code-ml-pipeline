from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def get_model(model_name, params=None):
    """
    Factory function to create ML models with hyperparameters
    """

    if params is None:
        params = {}

    if model_name == "Logistic Regression":
        return LogisticRegression(**params)

    elif model_name == "Decision Tree":
        return DecisionTreeClassifier(**params)

    else:
        raise ValueError(f"Unsupported model: {model_name}")
