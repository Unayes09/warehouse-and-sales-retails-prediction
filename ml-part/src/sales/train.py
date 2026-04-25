import os

import joblib
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from src.sales.model_selection import tune_sales_models
from src.sales.preprocessing import load_and_prepare_sales_data


def run_sales_pipeline(data_path: str = "./data/Warehouse_and_Retail_Sales.csv"):
    os.makedirs("./output", exist_ok=True)

    print("Loading and preparing sales data...")
    X, y, le_item, le_type = load_and_prepare_sales_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\n" + "=" * 40)
    print("🏆 TUNING SALES FORECASTING MODELS")
    print("=" * 40)
    best_model, best_name = tune_sales_models(X_train, y_train)

    predictions = best_model.predict(X_test)
    ml_mae = mean_absolute_error(y_test, predictions)
    baseline_mae = mean_absolute_error(y_test, X_test["LAST_MONTH_SALES"])

    print("\n" + "=" * 40)
    print("📈 FINAL SALES MODEL PERFORMANCE")
    print("=" * 40)
    print(f"Champion Algorithm:          {best_name}")
    print(f"Average Retail Sale:         {y_test.mean():.2f} units")
    print(f"Dumb Baseline MAE:           {baseline_mae:.2f} units")
    print(f"Tuned Champion MAE:          {ml_mae:.2f} units")

    improvement = ((baseline_mae - ml_mae) / baseline_mae) * 100 if baseline_mae > 0 else 0
    print(f"Model Efficiency Gain:       {improvement:.1f}% better than baseline")

    print("\nExporting winning model and encoders to ./output/ folder...")
    joblib.dump(best_model, "./output/sales_champion_model.joblib")
    joblib.dump(le_item, "./output/sales_le_item.joblib")
    joblib.dump(le_type, "./output/sales_le_type.joblib")
    print("✅ Sales Pipeline complete!")


if __name__ == "__main__":
    run_sales_pipeline()
