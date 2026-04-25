import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.sales.train import run_sales_pipeline


if __name__ == "__main__":
    run_sales_pipeline()
