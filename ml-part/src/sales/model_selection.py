from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV


def tune_sales_models(X_train, y_train):
    regressor_grids = {
        "RandomForest": {
            "model": RandomForestRegressor(random_state=42),
            "params": {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]},
        },
        "GradientBoosting": {
            "model": GradientBoostingRegressor(random_state=42),
            "params": {
                "n_estimators": [50, 100, 150],
                "learning_rate": [0.05, 0.1, 0.2],
            },
        },
        "RidgeRegression": {"model": Ridge(), "params": {"alpha": [0.1, 1.0, 10.0]}},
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
        search.fit(X_train, y_train)
        current_mae = -search.best_score_

        if current_mae < best_score:
            best_score = current_mae
            best_model = search.best_estimator_
            best_name = name

    return best_model, best_name
