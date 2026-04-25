# ML Part - Structured Training Pipelines

This folder contains the full machine learning training setup used by `fastapi-part`.
All model behavior stays the same; code is now organized professionally into preprocessing, model selection, and pipeline execution modules.

## Project Structure

```text
ml-part/
├── data/
│   └── Warehouse_and_Retail_Sales.csv
├── output/                                # generated .joblib files
├── scripts/
│   ├── run_sales.py
│   └── run_retail_transfer.py
├── src/
│   ├── sales/
│   │   ├── preprocessing.py
│   │   ├── model_selection.py
│   │   └── train.py
│   └── retail_transfer/
│       ├── preprocessing.py
│       ├── model_selection.py
│       └── train.py
├── requirements.txt
└── README.md
```

## Install

```bash
pip install -r requirements.txt
```

## Run Pipelines

From `ml-part` root:

```bash
python scripts/run_sales.py
python scripts/run_retail_transfer.py
```

## Generated Artifacts

After run, models and encoders are exported in `output/`:
- `sales_champion_model.joblib`
- `sales_le_item.joblib`
- `sales_le_type.joblib`
- `gatekeeper_model.joblib`
- `calculator_model.joblib`
- `le_supplier.joblib`
- `le_item.joblib`
- `le_type.joblib`

## Output - Retail Transfer

```text
========================================
📊 EXPLORATORY DATA ANALYSIS (EDA)
========================================
Total usable records: 307,477
Zero-Inflated Check: 61.25% of historical records have 0 transfers.

Encoding text categories and engineering features...

========================================
🤖 STAGE 1: TUNING GATEKEEPER MODELS (Yes/No Transfer)
========================================
Tuning RandomForest...
Tuning GradientBoosting...
Tuning KNN...
✅ Best Gatekeeper: RandomForest (Accuracy: 0.878)

========================================
🧮 STAGE 2: TUNING CALCULATOR MODELS (Transfer Amount)
========================================
Tuning RandomForest...
Tuning GradientBoosting...
Tuning RidgeRegression...
Tuning KNN...
✅ Best Calculator: RandomForest (Cross-Val MAE: 6.089)

========================================
📈 FINAL MODEL PERFORMANCE REPORT
========================================
Champion Gatekeeper:         RandomForest
Champion Calculator:         RandomForest
Average Transfer Size:       8.13 units
Dumb Baseline MAE:           3.82 units
Tuned Two-Stage ML MAE:      3.03 units
Model Efficiency Gain:       20.7% better than baseline

Exporting winning models and encoders to ./output/ folder...
✅ Pipeline complete. Production files saved successfully in ./output!
```

## Output - Sales Forecasting

```text
========================================
🏆 TUNING SALES FORECASTING MODELS
========================================
Tuning RandomForest...
Tuning GradientBoosting...
Tuning RidgeRegression...

========================================
📈 FINAL SALES MODEL PERFORMANCE
========================================
Champion Algorithm:          RandomForest
Average Retail Sale:         8.08 units
Dumb Baseline MAE:           3.51 units
Tuned Champion MAE:          2.26 units
Model Efficiency Gain:       35.7% better than baseline

Exporting winning model and encoders to ./output/ folder...
✅ Sales Pipeline complete!
```