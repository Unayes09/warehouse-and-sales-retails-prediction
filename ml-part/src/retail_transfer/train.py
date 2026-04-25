import os

import joblib
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from src.retail_transfer.model_selection import tune_calculator, tune_gatekeeper
from src.retail_transfer.preprocessing import load_and_prepare_transfer_data


def run_transfer_pipeline(data_path: str = "./data/Warehouse_and_Retail_Sales.csv"):
    os.makedirs("./output", exist_ok=True)

    print("Loading and preparing data...")
    print("\n" + "=" * 40)
    print("📊 EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 40)
    X, y_binary, y_continuous, le_supplier, le_item, le_type = load_and_prepare_transfer_data(
        data_path
    )

    X_train, X_test, y_train_bin, y_test_bin, y_train_cont, y_test_cont = train_test_split(
        X, y_binary, y_continuous, test_size=0.2, random_state=42
    )

    print("\nEncoding text categories and engineering features...")

    print("\n" + "=" * 40)
    print("🤖 STAGE 1: TUNING GATEKEEPER MODELS (Yes/No Transfer)")
    print("=" * 40)
    best_gatekeeper, best_gatekeeper_name, best_gatekeeper_score = tune_gatekeeper(
        X_train, y_train_bin
    )
    print(f"✅ Best Gatekeeper: {best_gatekeeper_name} (Accuracy: {best_gatekeeper_score:.3f})")

    print("\n" + "=" * 40)
    print("🧮 STAGE 2: TUNING CALCULATOR MODELS (Transfer Amount)")
    print("=" * 40)
    X_train_filtered = X_train[y_train_bin == 1]
    y_train_cont_filtered = y_train_cont[y_train_bin == 1]
    best_calculator, best_calc_name, best_calc_score = tune_calculator(
        X_train_filtered, y_train_cont_filtered
    )
    print(f"✅ Best Calculator: {best_calc_name} (Cross-Val MAE: {best_calc_score:.3f})")

    gatekeeper_preds = best_gatekeeper.predict(X_test)
    calculator_preds = best_calculator.predict(X_test)
    final_predictions = gatekeeper_preds * calculator_preds

    ml_mae = mean_absolute_error(y_test_cont, final_predictions)
    baseline_mae = mean_absolute_error(y_test_cont, X_test["LAST_MONTH_TRANSFERS"])

    print("\n" + "=" * 40)
    print("📈 FINAL MODEL PERFORMANCE REPORT")
    print("=" * 40)
    print(f"Champion Gatekeeper:         {best_gatekeeper_name}")
    print(f"Champion Calculator:         {best_calc_name}")
    print(f"Average Transfer Size:       {y_test_cont.mean():.2f} units")
    print(f"Dumb Baseline MAE:           {baseline_mae:.2f} units")
    print(f"Tuned Two-Stage ML MAE:      {ml_mae:.2f} units")
    improvement = ((baseline_mae - ml_mae) / baseline_mae) * 100 if baseline_mae > 0 else 0
    print(f"Model Efficiency Gain:       {improvement:.1f}% better than baseline")

    print("\nExporting winning models and encoders to ./output/ folder...")
    joblib.dump(best_gatekeeper, "./output/gatekeeper_model.joblib")
    joblib.dump(best_calculator, "./output/calculator_model.joblib")
    joblib.dump(le_supplier, "./output/le_supplier.joblib")
    joblib.dump(le_item, "./output/le_item.joblib")
    joblib.dump(le_type, "./output/le_type.joblib")
    print("✅ Pipeline complete. Production files saved successfully in ./output!")


if __name__ == "__main__":
    run_transfer_pipeline()
