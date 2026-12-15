"""Task 1 - load, clean and explore the Malligai Fibernet customer data."""
import os
import sys

import matplotlib

matplotlib.use("Agg")  # no window needed - we only save a PNG
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_PATH = "data/customers.csv"
OUT_DIR = "out"
INT_COLUMNS = ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]


def load_raw(path):
    """Read every value as text, exactly as stored in the file."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    """Apply the 8 cleaning rules (R1-R8) in order and return a NEW DataFrame."""
    df = raw.copy()  # the input must not change
    columns = list(raw.columns)

    # R1: remove spaces at the start and end of every value
    df = df.apply(lambda col: col.astype(str).str.strip())

    # R2: Title case for plan and area_type
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: monthly_fee -> whole number ("Rs 1,099" -> 1099)
    fee = (df["monthly_fee"].str.replace(r"(?i)rs\.?", "", regex=True)
           .str.replace(",", "", regex=False).str.strip())
    df["monthly_fee"] = pd.to_numeric(fee, errors="coerce")

    # R4: churned -> 1 / 0, drop anything that is not yes / no
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df[df["churned"].notna()]

    # R5: drop repeated customer_id, keep the first
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # R6: tenure must be a whole number >= 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    keep = tenure.notna() & (tenure >= 1) & (tenure == tenure.round())
    df = df[keep].copy()
    df["tenure_months"] = tenure[keep].astype(int)

    # R7: avg_speed_mbps -> number, missing stays NaN (filled later, in the pipeline)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: integer columns, original column order, fresh index
    df["monthly_fee"] = df["monthly_fee"].astype(int)
    df["churned"] = df["churned"].astype(int)
    for col in INT_COLUMNS:
        df[col] = pd.to_numeric(df[col]).astype(int)
    return df[columns].reset_index(drop=True)


def rows_removed(raw):
    """Count how many rows rules R4, R5 and R6 remove (used for the Report table)."""
    df = raw.apply(lambda col: col.astype(str).str.strip())
    counts = {}
    ok = df["churned"].str.lower().isin(["yes", "no"])
    counts["R4"] = int((~ok).sum())
    df = df[ok]
    dup = df.duplicated(subset="customer_id", keep="first")
    counts["R5"] = int(dup.sum())
    df = df[~dup]
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    counts["R6"] = int((~(tenure.notna() & (tenure >= 1) & (tenure == tenure.round()))).sum())
    return counts


def churn_rate_by(df, column):
    """Churn rate in % for each value of `column`, 1 decimal, sorted smallest first."""
    rate = df.groupby(column)["churned"].mean() * 100
    return rate.round(1).sort_index()


def make_chart(clean, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ["payment_mode", "support_calls_last_3m"]):
        rates = churn_rate_by(clean, col)
        ax.bar([str(i) for i in rates.index], rates.values, color="#1f3864")
        ax.set_title(f"Churn % by {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Churn rate (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else DEFAULT_PATH
    raw = load_raw(path)
    clean = clean_customers(raw)
    os.makedirs(OUT_DIR, exist_ok=True)
    clean.to_csv(os.path.join(OUT_DIR, "customers_clean.csv"), index=False)
    make_chart(clean, os.path.join(OUT_DIR, "eda.png"))
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {int(clean['avg_speed_mbps'].isna().sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
