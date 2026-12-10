"""
generate_sample_data.py
Creates a realistic (but fake) sales dataset for testing SalesSense.
Run it once:  python generate_sample_data.py
"""

import numpy as np
import pandas as pd

# A fixed "seed" means you get the same data every time you run this.
rng = np.random.default_rng(42)

# ---------- 1. Products: name -> (category, price) ----------
PRODUCTS = {
    "Laptop":            ("Electronics", 55000),
    "Smartphone":        ("Electronics", 28000),
    "Wireless Earbuds":  ("Electronics", 3500),
    "Smart Watch":       ("Electronics", 8500),
    "Office Chair":      ("Furniture",   7500),
    "Study Desk":        ("Furniture",   9500),
    "Bookshelf":         ("Furniture",   5200),
    "Notebook Pack":     ("Stationery",  350),
    "Gel Pen Set":       ("Stationery",  180),
    "Desk Organizer":    ("Stationery",  650),
    "Running Shoes":     ("Fashion",     3200),
    "Backpack":          ("Fashion",     1800),
    "Sunglasses":        ("Fashion",     1500),
    "Blender":           ("Home & Kitchen", 2800),
    "Air Fryer":         ("Home & Kitchen", 6500),
    "Cookware Set":      ("Home & Kitchen", 4200),
}
REGIONS = ["North", "South", "East", "West"]

N_ORDERS = 1500

# ---------- 2. Random dates (more sales in Oct-Dec, like a real shop) ----------
all_days = pd.date_range("2024-01-01", "2025-12-31", freq="D")
month_weight = {1: 0.9, 2: 0.8, 3: 0.9, 4: 0.9, 5: 1.0, 6: 1.0,
                7: 0.9, 8: 1.0, 9: 1.1, 10: 1.4, 11: 1.6, 12: 1.7}
weights = np.array([month_weight[d.month] for d in all_days])
weights = weights / weights.sum()
order_dates = rng.choice(all_days, size=N_ORDERS, p=weights)

# ---------- 3. Build the table ----------
product_names = list(PRODUCTS.keys())
# Cheaper products sell more often
prices_list = np.array([PRODUCTS[p][1] for p in product_names], dtype=float)
product_probs = (1 / prices_list) ** 0.35
product_probs = product_probs / product_probs.sum()
chosen_products = rng.choice(product_names, size=N_ORDERS, p=product_probs)

df = pd.DataFrame({
    "Order ID": [f"ORD-{i:05d}" for i in range(1, N_ORDERS + 1)],
    "Order Date": pd.to_datetime(order_dates),
    "Customer ID": [f"CUST-{n:04d}" for n in rng.integers(1, 401, N_ORDERS)],
    "Product": chosen_products,
    "Category": [PRODUCTS[p][0] for p in chosen_products],
    "Region": rng.choice(REGIONS, size=N_ORDERS),
    "Quantity": rng.choice([1, 2, 3, 4, 5], size=N_ORDERS,
                           p=[0.55, 0.25, 0.10, 0.06, 0.04]),
    "Unit Price": [PRODUCTS[p][1] for p in chosen_products],
})
df["Total Sales"] = df["Quantity"] * df["Unit Price"]
df = df.sort_values("Order Date").reset_index(drop=True)

# ---------- 4. Make the data messy on purpose (to test cleaning) ----------
# (a) Missing values
df.loc[rng.choice(df.index, 25, replace=False), "Region"] = np.nan
df.loc[rng.choice(df.index, 15, replace=False), "Quantity"] = np.nan
df.loc[rng.choice(df.index, 15, replace=False), "Total Sales"] = np.nan

# (b) A few prices stored as text like "$3,500.00" (wrong data type)
df["Unit Price"] = df["Unit Price"].astype(object)
for i in rng.choice(df.index, 12, replace=False):
    df.at[i, "Unit Price"] = f"${float(df.at[i, 'Unit Price']):,.2f}"

# (c) Duplicate rows
duplicates = df.sample(20, random_state=1)
df = pd.concat([df, duplicates]).sort_values("Order Date").reset_index(drop=True)

# ---------- 5. Save ----------
df.to_csv("data/sample_sales.csv", index=False)
print(f"Done! Saved {len(df)} rows to data/sample_sales.csv")