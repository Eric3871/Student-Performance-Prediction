"""Model definitions for the Student Performance Prediction project.

Created in Step 5 (Implement selected models). Every model is wrapped in a
Pipeline with the shared preprocessor from preprocessing.py, so scaling is
fitted on the training data only.

The comparison step can rebuild the exact models used here with:

    settings = json.load(open("../project_outputs/models/model_settings.json"))
    pipelines = build_pipelines(features, settings["tuned_params"])
"""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from preprocessing import build_preprocessor

RANDOM_STATE = 42

MODEL_NAMES = [
    "Mean baseline",
    "Linear Regression",
    "Decision Tree",
    "Random Forest",
]


def _base_models():
    """Unfitted estimators with default or fixed settings."""
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def build_pipeline(name, features=None, params=None):
    """Return one unfitted Pipeline: shared preprocessing + the named model.

    params: optional dict of model settings, e.g. {"max_depth": 5}. Keys may
    use the "model__" prefix that GridSearchCV reports; it is removed here.
    """
    model = _base_models()[name]
    if params:
        model.set_params(**{k.replace("model__", ""): v for k, v in params.items()})
    return Pipeline([
        ("preprocess", build_preprocessor(features)),
        ("model", model),
    ])


def build_pipelines(features=None, tuned_params=None):
    """Return all four unfitted pipelines, using tuned settings if given."""
    tuned_params = tuned_params or {}
    return {
        name: build_pipeline(name, features, tuned_params.get(name))
        for name in MODEL_NAMES
    }
