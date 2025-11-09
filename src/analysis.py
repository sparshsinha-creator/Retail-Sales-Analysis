import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    # Numeric columns ensure dtype
    for col in ["Unit price","Quantity","cogs","Tax 5%","Total","gross income","Rating"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Feature engineering
    df["month"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    df["revenue"] = df["Total"]
    df["profit"] = df["gross income"].fillna(0.0)
    df["basket_size"] = df["Quantity"]
    return df

def kpis(df: pd.DataFrame) -> dict:
    return {
        "revenue_total": float(df["revenue"].sum()),
        "revenue_avg_per_txn": float(df["revenue"].mean()),
        "profit_total": float(df["profit"].sum()),
        "avg_basket_size": float(df["basket_size"].mean()),
        "n_transactions": int(len(df)),
    }

def plot_monthly_revenue(df: pd.DataFrame, out_path: str):
    monthly = df.groupby("month")["revenue"].sum()
    plt.figure()
    monthly.plot(kind="line", marker="o", title="Monthly Revenue")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_top_products(df: pd.DataFrame, out_path: str, top_n: int = 6):
    prod = df.groupby("Product line")[["revenue","profit"]].sum().sort_values("revenue", ascending=False).head(top_n)
    plt.figure()
    prod["revenue"].plot(kind="bar", title=f"Top {top_n} Product Lines by Revenue")
    plt.xlabel("Product Line"); plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_city_product_heatmap(df: pd.DataFrame, out_path: str):
    # Pivot to revenue matrix
    pv = df.pivot_table(index="City", columns="Product line", values="revenue", aggfunc="sum").fillna(0.0)
    plt.figure()
    plt.imshow(pv.values, aspect="auto")
    plt.xticks(range(len(pv.columns)), pv.columns, rotation=45, ha="right")
    plt.yticks(range(len(pv.index)), pv.index)
    plt.title("City vs Product Line Revenue (Heatmap)")
    plt.colorbar(label="Revenue")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

if __name__ == "__main__":
    data_path = "data/supermarket_sales_sample.csv"
    df = load_data(data_path)
    df = clean_and_engineer(df)
    print("KPIs:", kpis(df))
    plot_monthly_revenue(df, "reports/figures/monthly_revenue.png")
    plot_top_products(df, "reports/figures/top_products.png")
    plot_city_product_heatmap(df, "reports/figures/city_product_heatmap.png")
    print("Figures saved to reports/figures/")
