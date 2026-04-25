import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.retail_transfer.train import run_transfer_pipeline


if __name__ == "__main__":
    run_transfer_pipeline()
