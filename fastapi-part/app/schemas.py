from pydantic import BaseModel

class SalesRequest(BaseModel):
    year: int
    month: int
    quarter: int
    item_code: str
    item_type: str
    last_month_sales: float
    sales_2_months_ago: float
    three_month_avg_sales: float
    momentum: float

class InventoryRequest(BaseModel):
    year: int
    month: int
    quarter: int
    supplier: str
    item_code: str
    item_type: str
    last_month_transfers: float
    three_month_avg_transfers: float
    last_month_sales: float
    three_month_avg_sales: float
    stock_deficit_last_month: float