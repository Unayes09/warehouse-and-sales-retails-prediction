import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_prepare_sales_data(file_path: str):
    df = pd.read_csv(file_path)

    essential_columns = ["YEAR", "MONTH", "ITEM CODE", "ITEM TYPE", "RETAIL SALES"]
    df = df[essential_columns].dropna()

    le_item = LabelEncoder()
    le_type = LabelEncoder()
    df["ITEM CODE"] = le_item.fit_transform(df["ITEM CODE"].astype(str))
    df["ITEM TYPE"] = le_type.fit_transform(df["ITEM TYPE"].astype(str))

    df = df.sort_values(by=["ITEM CODE", "YEAR", "MONTH"])
    df["LAST_MONTH_SALES"] = df.groupby("ITEM CODE")["RETAIL SALES"].shift(1)
    df["SALES_2_MONTHS_AGO"] = df.groupby("ITEM CODE")["RETAIL SALES"].shift(2)
    df["3_MONTH_AVG_SALES"] = df.groupby("ITEM CODE")["RETAIL SALES"].transform(
        lambda x: x.shift(1).rolling(window=3).mean()
    )
    df["MOMENTUM"] = df["LAST_MONTH_SALES"] - df["3_MONTH_AVG_SALES"]
    df["QUARTER"] = (df["MONTH"] - 1) // 3 + 1
    df = df.dropna()

    feature_cols = [
        "YEAR",
        "MONTH",
        "QUARTER",
        "ITEM CODE",
        "ITEM TYPE",
        "LAST_MONTH_SALES",
        "SALES_2_MONTHS_AGO",
        "3_MONTH_AVG_SALES",
        "MOMENTUM",
    ]

    X = df[feature_cols]
    y = df["RETAIL SALES"]
    return X, y, le_item, le_type
