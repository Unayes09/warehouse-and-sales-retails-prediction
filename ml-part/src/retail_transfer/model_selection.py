from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


def tune_gatekeeper(X_train, y_train_bin):
    classifier_grids = {
        "RandomForest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]},
        },
        "GradientBoosting": {
            "model": GradientBoostingClassifier(random_state=42),
            "params": {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]},
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {"n_neighbors": [3, 5, 9], "weights": ["uniform", "distance"]},
        },
    }

    best_model = None
    best_score = 0
    best_name = ""
    for name, config in classifier_grids.items():
        print(f"Tuning {name}...")
        search = RandomizedSearchCV(
            config["model"],
            config["params"],
            n_iter=5,
            cv=3,
            scoring="accuracy",
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train_bin)
        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_model = search.best_estimator_
            best_name = name
    return best_model, best_name, best_score


def tune_calculator(X_train_filtered, y_train_cont_filtered):
    regressor_grids = {
        "RandomForest": {
            "model": RandomForestRegressor(random_state=42),
            "params": {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]},
        },
        "GradientBoosting": {
            "model": GradientBoostingRegressor(random_state=42),
            "params": {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]},
        },
        "RidgeRegression": {"model": Ridge(), "params": {"alpha": [0.1, 1.0, 10.0]}},
        "KNN": {"model": KNeighborsRegressor(), "params": {"n_neighbors": [3, 5, 9]}},
    }

    best_model = None
    best_score = float("inf")
    best_name = ""
    for name, config in regressor_grids.items():
        print(f"Tuning {name}...")
        search = RandomizedSearchCV(
            config["model"],
            config["params"],
            n_iter=5,
            cv=3,
            scoring="neg_mean_absolute_error",
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train_filtered, y_train_cont_filtered)
        current_mae = -search.best_score_
        if current_mae < best_score:
            best_score = current_mae
            best_model = search.best_estimator_
            best_name = name
    return best_model, best_name, best_score
