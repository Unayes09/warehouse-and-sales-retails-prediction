import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_prepare_transfer_data(file_path: str):
    df = pd.read_csv(file_path)
    essential_columns = [
        "YEAR",
        "MONTH",
        "SUPPLIER",
        "ITEM CODE",
        "ITEM TYPE",
        "RETAIL SALES",
        "RETAIL TRANSFERS",
    ]
    df = df[essential_columns].dropna()

    print(f"Total usable records: {len(df):,}")
    zero_transfers = (df["RETAIL TRANSFERS"] == 0).sum()
    zero_percentage = (zero_transfers / len(df)) * 100
    print(
        f"Zero-Inflated Check: {zero_percentage:.2f}% of historical records have 0 transfers."
    )

    le_supplier = LabelEncoder()
    le_item = LabelEncoder()
    le_type = LabelEncoder()
    df["SUPPLIER"] = le_supplier.fit_transform(df["SUPPLIER"].astype(str))
    df["ITEM CODE"] = le_item.fit_transform(df["ITEM CODE"].astype(str))
    df["ITEM TYPE"] = le_type.fit_transform(df["ITEM TYPE"].astype(str))

    df = df.sort_values(by=["ITEM CODE", "YEAR", "MONTH"])
    df["LAST_MONTH_TRANSFERS"] = df.groupby("ITEM CODE")["RETAIL TRANSFERS"].shift(1)
    df["3_MONTH_AVG_TRANSFERS"] = df.groupby("ITEM CODE")["RETAIL TRANSFERS"].transform(
        lambda x: x.shift(1).rolling(window=3).mean()
    )
    df["LAST_MONTH_SALES"] = df.groupby("ITEM CODE")["RETAIL SALES"].shift(1)
    df["3_MONTH_AVG_SALES"] = df.groupby("ITEM CODE")["RETAIL SALES"].transform(
        lambda x: x.shift(1).rolling(window=3).mean()
    )
    df["STOCK_DEFICIT_LAST_MONTH"] = df["LAST_MONTH_SALES"] - df["LAST_MONTH_TRANSFERS"]
    df["QUARTER"] = (df["MONTH"] - 1) // 3 + 1
    df = df.dropna()

    feature_cols = [
        "YEAR",
        "MONTH",
        "QUARTER",
        "SUPPLIER",
        "ITEM CODE",
        "ITEM TYPE",
        "LAST_MONTH_TRANSFERS",
        "3_MONTH_AVG_TRANSFERS",
        "LAST_MONTH_SALES",
        "3_MONTH_AVG_SALES",
        "STOCK_DEFICIT_LAST_MONTH",
    ]
    X = df[feature_cols]
    y_binary = (df["RETAIL TRANSFERS"] > 0).astype(int)
    y_continuous = df["RETAIL TRANSFERS"]
    return X, y_binary, y_continuous, le_supplier, le_item, le_type
