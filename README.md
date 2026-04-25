# Warehouse and Retail Sales Intelligence

End-to-end machine learning and API project for retail demand forecasting and inventory transfer optimization.

## Dataset Source

This project uses the public Kaggle dataset:  
[Warehouse and Retail Sales Dataset](https://www.kaggle.com/datasets/lalit7881/warehouse-and-retail-sales)

The dataset includes:
- Item-level sales data
- Department/category information
- Monthly aggregated records
- Inventory movement (inflow/outflow style transfer signals)
- Warehouse and retail channel activity

## What This Project Tries to Solve

This project addresses two core retail operations problems:
- **Demand forecasting**: Predicting upcoming item-level retail sales
- **Transfer optimization**: Estimating how much stock should move from warehouse to retail

Together, these help reduce stockouts, avoid overstock, and improve replenishment decisions.

## What We Consider as Model Inputs

The training pipelines use a combination of:
- Temporal fields: `YEAR`, `MONTH`, `QUARTER`
- Product/category fields: `ITEM CODE`, `ITEM TYPE`
- Supplier field (for transfer flow): `SUPPLIER`
- Lag and rolling features:
  - `LAST_MONTH_SALES`
  - `SALES_2_MONTHS_AGO`
  - `3_MONTH_AVG_SALES`
  - `LAST_MONTH_TRANSFERS`
  - `3_MONTH_AVG_TRANSFERS`
- Engineered signal features:
  - `MOMENTUM`
  - `STOCK_DEFICIT_LAST_MONTH`

## Algorithms and Optimization Techniques

### Sales Forecasting
- Candidate algorithms: `RandomForestRegressor`, `GradientBoostingRegressor`, `Ridge`
- Selection method: `RandomizedSearchCV` with cross-validation
- Evaluation metric: `MAE (Mean Absolute Error)`

### Retail Transfer Optimization
- Stage 1 (Gatekeeper): binary classification (transfer needed or not)
  - `RandomForestClassifier`, `GradientBoostingClassifier`, `KNeighborsClassifier`
- Stage 2 (Calculator): regression for transfer quantity
  - `RandomForestRegressor`, `GradientBoostingRegressor`, `Ridge`, `KNeighborsRegressor`
- Selection method: `RandomizedSearchCV` with cross-validation
- Final objective: lower MAE than baseline heuristic

## Why This Is Useful (Business Benefit)

- Better shelf availability through smarter replenishment timing
- Lower unnecessary transfer cost by filtering no-need transfers
- Faster decision support for planning teams via API-ready outputs
- Explainable business signals (trend/status/action) in predictions

## Repository Structure

```text
warehouse-and-retail-sales/
├── ml-part/         # model training pipelines and exported artifacts
└── fastapi-part/    # inference API built on trained models
```

## Where to Find Detailed Outputs and Usage

- Full ML training flow, artifacts, and detailed sample outputs:  
  See `ml-part/README.md`
- API endpoints, request/response formats, and run guide:  
  See `fastapi-part/README.md`

## Quick Start

1. Train models from `ml-part` (exports `.joblib` artifacts)
2. Place/keep required model artifacts under `fastapi-part/output`
3. Run FastAPI service from `fastapi-part`
4. Test endpoints from Swagger docs
