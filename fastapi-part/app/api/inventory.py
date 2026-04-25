from fastapi import APIRouter, HTTPException
import pandas as pd
import joblib
from app.schemas import InventoryRequest

router = APIRouter()

# 1. Load Models into Memory for this specific router
try:
    gatekeeper = joblib.load('./output/gatekeeper_model.joblib')
    calculator = joblib.load('./output/calculator_model.joblib')
    le_supplier = joblib.load('./output/le_supplier.joblib')
    le_item = joblib.load('./output/le_item.joblib')
    le_type = joblib.load('./output/le_type.joblib')
except FileNotFoundError:
    print("❌ Warning: Inventory .joblib files not found in ./output/")

# 2. Business Logic
def generate_alert(predicted_transfer: float, deficit: float):
    if predicted_transfer > 10 and deficit > 5:
        return {"status": "🔴 CRITICAL RESTOCK", "message": f"Deficit: {deficit:.2f}. Ship immediately."}
    elif deficit < -10 and predicted_transfer == 0:
        return {"status": "🟡 OVERSTOCK WARNING", "message": f"Overstock: {abs(deficit):.2f}. Hold shipments."}
    elif predicted_transfer > 0:
        return {"status": "🟢 ROUTINE TRANSFER", "message": "Standard restock required."}
    else:
        return {"status": "⚪ HEALTHY INVENTORY", "message": "No action needed."}

# 3. Endpoint
@router.post("/optimize")
def optimize_inventory(req: InventoryRequest):
    try:
        encoded_supplier = le_supplier.transform([req.supplier])[0]
        encoded_item = le_item.transform([req.item_code])[0]
        encoded_type = le_type.transform([req.item_type])[0]

        input_data = pd.DataFrame([{
            'YEAR': req.year, 'MONTH': req.month, 'QUARTER': req.quarter,
            'SUPPLIER': encoded_supplier, 'ITEM CODE': encoded_item, 'ITEM TYPE': encoded_type,
            'LAST_MONTH_TRANSFERS': req.last_month_transfers,
            '3_MONTH_AVG_TRANSFERS': req.three_month_avg_transfers,
            'LAST_MONTH_SALES': req.last_month_sales,
            '3_MONTH_AVG_SALES': req.three_month_avg_sales,
            'STOCK_DEFICIT_LAST_MONTH': req.stock_deficit_last_month
        }])

        needs_transfer = gatekeeper.predict(input_data)[0]
        
        if needs_transfer == 1:
            raw_prediction = calculator.predict(input_data)[0]
            final_transfer_amount = round(raw_prediction, 0) 
        else:
            final_transfer_amount = 0.0

        alert = generate_alert(final_transfer_amount, req.stock_deficit_last_month)

        return {
            "item_code": req.item_code,
            "recommended_transfer_units": final_transfer_amount,
            "business_intelligence": alert
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Inventory Encoding Error: {str(e)}")