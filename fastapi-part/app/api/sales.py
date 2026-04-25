from fastapi import APIRouter, HTTPException
import pandas as pd
import joblib
from app.schemas import SalesRequest

router = APIRouter()

# 1. Load Models into Memory for this specific router
try:
    sales_model = joblib.load('./output/sales_champion_model.joblib')
    sales_le_item = joblib.load('./output/sales_le_item.joblib')
    sales_le_type = joblib.load('./output/sales_le_type.joblib')
except FileNotFoundError:
    print("❌ Warning: Sales .joblib files not found in ./output/")

# 2. Business Logic
def generate_sales_insight(predicted_sales: float, momentum: float, avg_sales: float):
    if momentum > 5 and predicted_sales > avg_sales:
        return {"trend": "🔥 SURGING DEMAND", "action": "Ensure high shelf visibility."}
    elif momentum < -5 and predicted_sales < avg_sales:
        return {"trend": "📉 COOLING DEMAND", "action": "Consider promotional discounts."}
    else:
        return {"trend": "📊 STABLE SALES", "action": "Proceed with normal operations."}

# 3. Endpoint
@router.post("/predict")
def predict_sales(req: SalesRequest):
    try:
        encoded_item = sales_le_item.transform([req.item_code])[0]
        encoded_type = sales_le_type.transform([req.item_type])[0]

        input_data = pd.DataFrame([{
            'YEAR': req.year, 'MONTH': req.month, 'QUARTER': req.quarter,
            'ITEM CODE': encoded_item, 'ITEM TYPE': encoded_type,
            'LAST_MONTH_SALES': req.last_month_sales,
            'SALES_2_MONTHS_AGO': req.sales_2_months_ago,
            '3_MONTH_AVG_SALES': req.three_month_avg_sales,
            'MOMENTUM': req.momentum
        }])

        raw_prediction = sales_model.predict(input_data)[0]
        final_prediction = max(0, round(raw_prediction, 2))

        insight = generate_sales_insight(final_prediction, req.momentum, req.three_month_avg_sales)

        return {
            "item_code": req.item_code,
            "forecasted_sales_units": final_prediction,
            "business_intelligence": insight
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Sales Encoding Error: {str(e)}")