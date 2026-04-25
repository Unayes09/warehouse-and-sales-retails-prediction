from fastapi import FastAPI
from app.api import sales, inventory

# Initialize the central application
app = FastAPI(
    title="AI Retail & Supply Chain Intelligence API",
    description="A unified API for demand forecasting and inventory optimization.",
    version="3.0"
)

# Register the modular routers
# This prepends tags and prefixes, making your API docs highly organized
app.include_router(sales.router, prefix="/sales", tags=["Sales Forecasting"])
app.include_router(inventory.router, prefix="/inventory", tags=["Inventory Optimization"])

# A simple health-check endpoint
@app.get("/", tags=["System"])
def system_health():
    return {"message": "Retail Intelligence API is online and functioning."}