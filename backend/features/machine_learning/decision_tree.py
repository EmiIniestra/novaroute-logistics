"""Decision Tree Regressor para predecir ``time_min``.

Divide los datos con reglas del tipo «variable <= umbral» y predice la media de
cada hoja. Es interpretable, pero se sobreajusta si crece demasiado; la curva
de profundidad permite observarlo.
"""

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from backend.features.machine_learning import config
from backend.features.machine_learning.preprocessing import build_preprocessor

NAME = "decision_tree"
PARAM_GRID = {
    "model__max_depth": [3, 4, 5, 6, 8, 10, None],
    "model__min_samples_leaf": [1, 5, 10, 20],
}
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]


def build_pipeline(seed: int = config.RANDOM_SEED, **params) -> Pipeline:
    """Preprocesamiento sin escalado + DecisionTreeRegressor."""
    return Pipeline([("preprocess", build_preprocessor(scale_numeric=False)),
                     ("model", DecisionTreeRegressor(random_state=seed, **params))])


def depth_curve(X, y, groups, seed: int = config.RANDOM_SEED):
    """RMSE de entrenamiento y de validación cruzada para varias profundidades."""
    train_rmse, cv_rmse = [], []
    for depth in DEPTHS:
        res = cross_validate(build_pipeline(seed, max_depth=depth), X, y, groups=groups,
                             cv=GroupKFold(config.CV_FOLDS),
                             scoring="neg_root_mean_squared_error", return_train_score=True)
        train_rmse.append(float(-res["train_score"].mean()))
        cv_rmse.append(float(-res["test_score"].mean()))
    return DEPTHS, train_rmse, cv_rmse
