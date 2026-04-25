# AI Retail & Supply Chain Intelligence API

FastAPI backend for two production ML use-cases:
- Sales demand forecasting
- Retail inventory transfer optimization

## Project Structure

```text
fastapi-part/
├── app/
│   ├── main.py
│   ├── schemas.py
│   └── api/
│       ├── sales.py
│       └── inventory.py
├── output/                         # .joblib files exported from ml-part
├── requirements.txt
└── README.md
```

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start API:
   ```bash
   uvicorn app.main:app --reload
   ```
3. Open docs:
   - Swagger UI: `http://127.0.0.1:8000/docs`
   - ReDoc: `http://127.0.0.1:8000/redoc`

## Endpoints

### `GET /`
Health check.

Response:
```json
{
  "message": "Retail Intelligence API is online and functioning."
}
```

### `POST /sales/predict`
Predict next-month sales using recent movement and momentum features.

Request:
```json
{
  "year": 2024,
  "month": 12,
  "quarter": 4,
  "item_code": "ITEM-101",
  "item_type": "Apparel",
  "last_month_sales": 150.0,
  "sales_2_months_ago": 120.0,
  "three_month_avg_sales": 110.0,
  "momentum": 40.0
}
```

Response:
```json
{
  "item_code": "ITEM-101",
  "forecasted_sales_units": 165.4,
  "business_intelligence": {
    "trend": "🔥 SURGING DEMAND",
    "action": "Ensure high shelf visibility."
  }
}
```

### `POST /inventory/optimize`
Two-stage ML recommendation:
1) Gatekeeper classifier decides if transfer is needed  
2) Calculator regressor estimates quantity

Request:
```json
{
  "year": 2024,
  "month": 11,
  "quarter": 4,
  "supplier": "ABC Logistics",
  "item_code": "ITEM-899",
  "item_type": "Electronics",
  "last_month_transfers": 5.0,
  "three_month_avg_transfers": 4.5,
  "last_month_sales": 18.0,
  "three_month_avg_sales": 12.0,
  "stock_deficit_last_month": 13.0
}
```

Response:
```json
{
  "item_code": "ITEM-899",
  "recommended_transfer_units": 15.0,
  "business_intelligence": {
    "status": "🔴 CRITICAL RESTOCK",
    "message": "Deficit: 13.00. Ship immediately."
  }
}
```

## Error Handling

Invalid payload or unseen labels return `400 Bad Request`.

Example:
```json
{
  "detail": "Sales Encoding Error: Unseen label 'UNKNOWN_ITEM' encountered."
}
```