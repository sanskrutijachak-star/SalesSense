"""
SalesSense - Smart Sales Analytics Dashboard
SalesSense: sales dashboard, analytics, data cleaning and reports.

Run with:  streamlit run app.py
"""

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ----------------------------------------------------------------------
# 1. BASIC SETTINGS
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="SalesSense",
    page_icon="📊",
    layout="wide",
)
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#a879ff", "#8b5cf6", "#c4a5ff", "#6d4ab8", "#d7c4ff"]


# ----------------------------------------------------------------------
# 1A. VISUAL DESIGN (Phase 5)
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --ss-bg: #100d19;
        --ss-panel: #1a1526;
        --ss-panel-soft: #241b35;
        --ss-border: #352747;
        --ss-accent: #a879ff;
        --ss-accent-dark: #8b5cf6;
        --ss-text: #f4efff;
        --ss-muted: #b0a4c5;
    }
    .stApp { background: radial-gradient(ellipse at 15% 0%, #241637 0%, #100d19 48%); color: var(--ss-text); }
    [data-testid="stHeader"] { background: rgba(16,13,25,.92); }
    [data-testid="stSidebar"] { background: #171222; border-right: 1px solid var(--ss-border); }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--ss-muted); }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #f4efff !important; }
    .block-container { padding-top: 2.1rem; padding-bottom: 3rem; max-width: 1480px; }
    h1 { color: #fbf8ff; font-weight: 760 !important; letter-spacing: -0.035em; }
    h2, h3 { color: #e9ddff; font-weight: 680 !important; letter-spacing: -0.02em; }
    p, label, [data-testid="stMarkdownContainer"] { color: #d7cde6; }
    [data-testid="stCaptionContainer"] { color: var(--ss-muted); }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #211a30, #191424);
        border: 1px solid #3b2b53; border-radius: 16px;
        padding: 18px 20px; box-shadow: 0 8px 26px rgba(0,0,0,.22); min-height: 116px;
    }
    [data-testid="stMetricLabel"] { color: #b9a9d2; font-size: .88rem; }
    [data-testid="stMetricValue"] { color: #ffffff; font-weight: 760; }
    [data-testid="stMetricDelta"] { color: #72d6a0; }
    [data-testid="stTabs"] button { font-weight: 620; color: #c3b5d8; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: #c6a5ff !important; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--ss-accent); }
    .stButton > button, .stDownloadButton > button {
        border: 1px solid #9b6af2; border-radius: 10px;
        background: linear-gradient(135deg, #8b5cf6, #6d3fc4);
        color: #ffffff; font-weight: 650; padding: .55rem 1rem; transition: all .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        color: #ffffff; background: #7444d0; border-color: #b18aff; transform: translateY(-1px);
    }
    [data-testid="stFileUploader"] section { background: #1b1528; border: 1px dashed #7652a8; border-radius: 14px; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--ss-border); border-radius: 12px; overflow: hidden; background: #1a1526; }
    [data-testid="stAlert"] { border-radius: 12px; }
    [data-testid="stExpander"] { border: 1px solid var(--ss-border); border-radius: 12px; background: #1a1526; }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] { border-radius: 9px; border-color: #49375f; background: #211a30; }
    [data-baseweb="select"] *, [data-baseweb="input"] input { color: #f4efff !important; }
    [data-testid="stRadio"] label, [data-testid="stCheckbox"] label { color: #ded4ed; }
    hr { border-color: var(--ss-border); }
    @media (max-width: 700px) { .block-container { padding: 1.2rem 1rem 2rem; } h1 { font-size: 1.8rem !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_sales.csv"

PAGES = ["🏠 Overview", "📈 Analysis", "🧹 Data & Cleaning", "📄 Report"]
DEFAULT_PAGE = "🏠 Overview"

NOT_AVAILABLE = "— not available —"

# Each row: (internal key, label shown to user, standard name, required?, keywords)
# The keywords are used to GUESS which CSV column matches. Nothing is hardcoded
# to one file: the user can always change the guess using the dropdowns.
COLUMN_ROLES = [
    ("date", "Order date", "Date", True,
     ["order date", "date", "sold on", "sale date", "invoice date", "timestamp"]),
    ("product", "Product name", "Product", True,
     ["product name", "product", "item name", "item", "sku"]),
    ("revenue", "Revenue / total sales", "Revenue", False,
     ["total sales", "revenue", "total amount", "total price", "sales amount",
      "amount", "total", "sales"]),
    ("quantity", "Quantity", "Quantity", False,
     ["quantity", "qty", "units sold", "units", "count"]),
    ("unit_price", "Unit price", "Unit Price", False,
     ["unit price", "price", "rate", "cost"]),
    ("category", "Category", "Category", False,
     ["category", "product category", "department", "segment"]),
    ("order_id", "Order ID", "Order ID", False,
     ["order id", "order number", "order no", "invoice number", "invoice", "transaction id"]),
]
STD_NAMES = {key: std for key, _, std, _, _ in COLUMN_ROLES}


# ----------------------------------------------------------------------
# 2. LOADING DATA
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Read CSV bytes into a DataFrame, trying two common encodings."""
    last_error = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise last_error


def load_data(uploaded_file):
    """Return (DataFrame, source name). Uses the sample file if nothing is uploaded."""
    try:
        if uploaded_file is not None:
            return read_csv_bytes(uploaded_file.getvalue()), uploaded_file.name
        if SAMPLE_PATH.exists():
            return read_csv_bytes(SAMPLE_PATH.read_bytes()), SAMPLE_PATH.name
        st.error("Sample file not found. Run `python generate_sample_data.py` or upload a CSV.")
    except pd.errors.EmptyDataError:
        st.error("That file is empty. Please upload a CSV that contains data.")
    except Exception as error:  # any other reading problem
        st.error(f"Sorry, I could not read that file as a CSV. Details: {error}")
    return None, None


# ----------------------------------------------------------------------
# 3. COLUMN MAPPING
# ----------------------------------------------------------------------
def normalise(text) -> str:
    """'Order Date' -> 'orderdate' (makes matching names easier)."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def guess_column(columns, keywords):
    """Find the CSV column that best matches a list of keywords."""
    normalised = {col: normalise(col) for col in columns}
    for keyword in keywords:                      # 1st pass: exact name match
        for col, norm in normalised.items():
            if norm == normalise(keyword):
                return col
    for keyword in keywords:                      # 2nd pass: name contains keyword
        for col, norm in normalised.items():
            if normalise(keyword) in norm:
                return col
    return None


def column_mapping_ui(raw_df: pd.DataFrame, source_name: str) -> dict:
    """Show dropdowns in the sidebar so the user can confirm/fix the column guesses."""
    columns = list(raw_df.columns)
    mapping = {}
    with st.sidebar.expander("🔗 Column mapping", expanded=False):
        st.caption(
            "I guessed which column is which. Change any dropdown if a guess is wrong. "
            "Provide either Revenue, or both Quantity and Unit price."
        )
        for key, label, _std, required, keywords in COLUMN_ROLES:
            guess = guess_column(columns, keywords)
            index = columns.index(guess) + 1 if guess in columns else 0
            choice = st.selectbox(
                label + (" *" if required else ""),
                [NOT_AVAILABLE] + columns,
                index=index,
                key=f"map_{key}_{source_name}",  # new file -> fresh guesses
            )
            mapping[key] = None if choice == NOT_AVAILABLE else choice
    return mapping


def validate_mapping(mapping: dict) -> list:
    """Return a list of problems (empty list = all good)."""
    problems = []
    if not mapping["date"]:
        problems.append("Please choose the **Order date** column.")
    if not mapping["product"]:
        problems.append("Please choose the **Product name** column.")
    if not mapping["revenue"] and not (mapping["quantity"] and mapping["unit_price"]):
        problems.append("Please choose a **Revenue** column, or both **Quantity** and **Unit price**.")
    return problems


# ----------------------------------------------------------------------
# 4. DATA CLEANING
# ----------------------------------------------------------------------
def to_number(series: pd.Series) -> pd.Series:
    """Turn text like '$3,500.00' into the number 3500.0. Bad values become NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(text, errors="coerce")


@st.cache_data(show_spinner=False)
def clean_data(raw: pd.DataFrame, mapping: dict):
    """
    Clean the raw data. Returns (clean DataFrame, log DataFrame).
    The log explains every cleaning step in plain language.
    """
    log = []

    def add(step, count, note):
        log.append({"Step": step, "Affected": int(count), "What I did": note})

    # --- Step 1: build a table using standard column names -------------
    df = pd.DataFrame(index=raw.index)
    for key, source in mapping.items():
        if source:
            df[STD_NAMES[key]] = raw[source]
    mapped_sources = {s for s in mapping.values() if s}
    for col in raw.columns:                      # keep other columns (e.g. Region)
        if col not in mapped_sources and col not in df.columns:
            df[col] = raw[col]

    # --- Step 2: tidy text (remove spaces, blank -> missing) ----------
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
            df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)

    # --- Step 3: remove duplicate rows --------------------------------
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()
    add("Duplicate rows removed", duplicates, "Dropped rows that were exact copies of another row.")

    # --- Step 4: fix data types ---------------------------------------
    dates = pd.to_datetime(df["Date"], errors="coerce", format="mixed")
    add("Invalid dates", (dates.isna() & df["Date"].notna()).sum(),
        "Values that are not real dates were marked missing.")
    df["Date"] = dates

    for col in ["Quantity", "Unit Price", "Revenue"]:
        if col in df.columns:
            original = df[col]
            converted = to_number(original)
            read_directly = pd.to_numeric(original, errors="coerce")
            fixed = converted.notna() & read_directly.isna() & original.notna()
            invalid = converted.isna() & original.notna()
            add(f"{col}: text converted to numbers", fixed.sum(),
                "Removed symbols such as $ and commas (e.g. '$3,500.00' became 3500).")
            add(f"{col}: invalid values", invalid.sum(),
                "Values that are not numbers were marked missing.")
            df[col] = converted

    # --- Step 5: make sure the numeric columns exist ------------------
    if "Quantity" not in df.columns:
        df["Quantity"] = 1.0
        add("Quantity column missing", len(df), "Assumed 1 unit per row.")
    if "Unit Price" not in df.columns:
        df["Unit Price"] = np.nan
    if "Revenue" not in df.columns:
        df["Revenue"] = np.nan

    # --- Step 6: fill gaps using the other columns (no guessing) ------
    gap = df["Revenue"].isna() & df["Quantity"].notna() & df["Unit Price"].notna()
    df.loc[gap, "Revenue"] = df.loc[gap, "Quantity"] * df.loc[gap, "Unit Price"]
    add("Revenue recalculated", gap.sum(), "Revenue = Quantity x Unit Price.")

    gap = df["Quantity"].isna() & df["Revenue"].notna() & (df["Unit Price"] > 0)
    df.loc[gap, "Quantity"] = (df.loc[gap, "Revenue"] / df.loc[gap, "Unit Price"]).round().clip(lower=1)
    add("Quantity recalculated", gap.sum(), "Quantity = Revenue / Unit Price.")

    gap = df["Unit Price"].isna() & df["Revenue"].notna() & (df["Quantity"] > 0)
    df.loc[gap, "Unit Price"] = df.loc[gap, "Revenue"] / df.loc[gap, "Quantity"]
    add("Unit price recalculated", gap.sum(), "Unit Price = Revenue / Quantity.")

    gap = df["Quantity"].isna()
    df.loc[gap, "Quantity"] = 1
    add("Quantity still missing", gap.sum(), "Assumed 1 unit.")

    # --- Step 7: drop rows we cannot analyse --------------------------
    for column, reason in [("Date", "no valid date"), ("Product", "no product name"),
                           ("Revenue", "revenue could not be worked out")]:
        bad = df[column].isna()
        add(f"Rows removed: {reason}", bad.sum(), "These rows cannot be analysed reliably.")
        df = df[~bad]

    bad = df["Revenue"] <= 0
    add("Rows removed: zero or negative revenue", bad.sum(),
        "Usually refunds or entry mistakes; removed so they do not distort totals.")
    df = df[~bad]

    # --- Step 8: fill remaining text gaps -----------------------------
    if "Category" not in df.columns:
        df["Category"] = "Uncategorised"
        add("Category column missing", len(df), "Labelled everything 'Uncategorised'.")
    filled = 0
    for col in df.columns:
        if col in ("Order ID", "Date") or pd.api.types.is_numeric_dtype(df[col]):
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        missing = df[col].isna()
        filled += int(missing.sum())
        df[col] = df[col].astype(object).where(~missing, "Unknown")
    add("Text gaps filled", filled, "Blank Category/Region/etc. values were labelled 'Unknown'.")

    # --- Step 9: order IDs, tidy numbers, helper columns ----------------
    generated = pd.Series([f"ROW-{i + 1}" for i in df.index], index=df.index)
    if "Order ID" not in df.columns:
        df["Order ID"] = generated
        add("Order ID column missing", len(df), "Created an ID for each row (1 row = 1 order).")
    else:
        missing = df["Order ID"].isna()
        df["Order ID"] = df["Order ID"].astype(object).where(~missing, generated).astype(str)
        add("Order IDs filled", missing.sum(), "Created an ID where it was blank.")

    if (df["Quantity"] % 1 == 0).all():
        df["Quantity"] = df["Quantity"].astype(int)
    df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    df["Year"] = df["Date"].dt.year

    df = df.sort_values("Date").reset_index(drop=True)
    return df, pd.DataFrame(log)


# ----------------------------------------------------------------------
# 5. PAGES
# ----------------------------------------------------------------------
def page_data_cleaning(raw_df, clean_df, log_df, source_name):
    st.title("🧹 Data & Cleaning")
    st.caption(f"Source file: **{source_name}**")

    removed = len(raw_df) - len(clean_df)
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True):
        st.metric("Rows in original file", f"{len(raw_df):,}")
    with c2, st.container(border=True):
        st.metric("Rows after cleaning", f"{len(clean_df):,}")
    with c3, st.container(border=True):
        st.metric("Rows removed", f"{removed:,}")
    with c4, st.container(border=True):
        st.metric("Date range", f"{clean_df['Date'].min():%b %Y} – {clean_df['Date'].max():%b %Y}")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Cleaning report", "Cleaned data", "Original data", "Missing values & types"]
    )

    with tab1:
        st.write("Here is everything I checked and fixed. Steps with **0** found nothing to fix.")
        st.dataframe(log_df, hide_index=True)

    with tab2:
        st.dataframe(clean_df.head(500), hide_index=True)
        st.caption(f"Showing the first {min(500, len(clean_df))} of {len(clean_df):,} rows.")
        st.download_button(
            "⬇️ Download cleaned CSV",
            data=clean_df.to_csv(index=False).encode("utf-8"),
            file_name="salessense_cleaned_data.csv",
            mime="text/csv",
        )

    with tab3:
        st.dataframe(raw_df.head(500), hide_index=True)

    with tab4:
        left, right = st.columns(2)
        with left:
            st.subheader("Missing values (original file)")
            missing = pd.DataFrame({
                "Column": raw_df.columns,
                "Missing values": raw_df.isna().sum().values,
                "% missing": (raw_df.isna().mean() * 100).round(1).values,
            })
            missing = missing[missing["Missing values"] > 0]
            if missing.empty:
                st.success("No missing values in the original file.")
            else:
                st.dataframe(missing, hide_index=True)
        with right:
            st.subheader("Column types (after cleaning)")
            types = pd.DataFrame({
                "Column": clean_df.columns,
                "Data type": clean_df.dtypes.astype(str).values,
            })
            st.dataframe(types, hide_index=True)


def page_coming_soon(title, message, clean_df):
    st.title(title)
    st.info(message)
    st.success(f"Your data is cleaned and ready: {len(clean_df):,} rows.")




# ----------------------------------------------------------------------
# 5. PHASE 4: OVERVIEW, ANALYSIS AND REPORT PAGES
# ----------------------------------------------------------------------
def page_overview(clean_df: pd.DataFrame, source_name: str):
    """Show the main business KPIs and a monthly revenue overview."""
    st.title("🏠 Sales Overview")
    st.caption(f"Sales performance summary · Source: {source_name}")

    total_revenue = float(clean_df["Revenue"].sum())
    total_orders = int(clean_df["Order ID"].nunique())
    average_order_value = total_revenue / total_orders if total_orders else 0
    total_products = int(clean_df["Product"].nunique())
    total_units = float(clean_df["Quantity"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True):
        st.metric("Total Revenue", f"₹{total_revenue:,.2f}")
    with c2, st.container(border=True):
        st.metric("Total Orders", f"{total_orders:,}")
    with c3, st.container(border=True):
        st.metric("Average Order Value", f"₹{average_order_value:,.2f}")
    with c4, st.container(border=True):
        st.metric("Unique Products", f"{total_products:,}")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Monthly Revenue")
        monthly = (
            clean_df.groupby("Month", as_index=False)["Revenue"]
            .sum()
            .sort_values("Month")
        )
        if not monthly.empty:
            fig = px.line(
                monthly, x="Month", y="Revenue", markers=True,
                labels={"Month": "Month", "Revenue": "Revenue (₹)"},
                title="Revenue trend over time"
            )
            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                hovermode="x unified",
                margin=dict(l=12, r=12, t=55, b=12),
                font=dict(family="Inter, sans-serif", color="#393449"),
            )
            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                margin=dict(l=12, r=12, t=55, b=12),
                font=dict(family="Inter, sans-serif", color="#393449"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("There is not enough date information to show a trend.")

    with right:
        st.subheader("Revenue by Category")
        category = (
            clean_df.groupby("Category", as_index=False)["Revenue"]
            .sum()
            .sort_values("Revenue", ascending=False)
        )
        if not category.empty:
            fig = px.pie(
                category, names="Category", values="Revenue",
                hole=0.45, title="Category contribution"
            )
            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                margin=dict(l=12, r=12, t=55, b=12),
                font=dict(family="Inter, sans-serif", color="#393449"),
            )
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Top 5 Products")
    top_products = (
        clean_df.groupby("Product", as_index=False)["Revenue"]
        .sum()
        .sort_values("Revenue", ascending=False)
        .head(5)
    )
    if not top_products.empty:
        fig = px.bar(
            top_products, x="Revenue", y="Product", orientation="h",
            labels={"Revenue": "Revenue (₹)", "Product": "Product"},
            title="Best-selling products by revenue"
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Total units sold: {total_units:,.0f}")


def page_analysis(clean_df: pd.DataFrame):
    """Interactive product, category and time-based analysis."""
    st.title("📈 Sales Analysis")
    st.caption("Explore product performance, categories and monthly trends.")

    tab1, tab2, tab3 = st.tabs(
        ["Product Analysis", "Category Analysis", "Monthly Analysis"]
    )

    with tab1:
        st.subheader("Product Performance")
        product_sales = (
            clean_df.groupby("Product", as_index=False)
            .agg(
                Revenue=("Revenue", "sum"),
                Units_Sold=("Quantity", "sum"),
                Orders=("Order ID", "nunique")
            )
            .sort_values("Revenue", ascending=False)
        )
        if not product_sales.empty:
            fig = px.bar(
                product_sales.head(15),
                x="Product", y="Revenue",
                title="Top 15 Products by Revenue",
                labels={"Revenue": "Revenue (₹)"}
            )
            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                margin=dict(l=12, r=12, t=55, b=12),
                font=dict(family="Inter, sans-serif", color="#393449"),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(product_sales, use_container_width=True, hide_index=True)
        else:
            st.info("No product data is available.")

    with tab2:
        st.subheader("Category Performance")
        category_sales = (
            clean_df.groupby("Category", as_index=False)
            .agg(
                Revenue=("Revenue", "sum"),
                Units_Sold=("Quantity", "sum"),
                Orders=("Order ID", "nunique")
            )
            .sort_values("Revenue", ascending=False)
        )
        if not category_sales.empty:
            left, right = st.columns(2)
            with left:
                fig = px.pie(
                    category_sales, names="Category", values="Revenue",
                    hole=0.4, title="Revenue share by category"
                )
                fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                margin=dict(l=12, r=12, t=55, b=12),
                font=dict(family="Inter, sans-serif", color="#393449"),
            )
            st.plotly_chart(fig, use_container_width=True)
            with right:
                fig = px.bar(
                    category_sales, x="Category", y="Revenue",
                    title="Revenue by category",
                    labels={"Revenue": "Revenue (₹)"}
                )
                fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                margin=dict(l=12, r=12, t=55, b=12),
                font=dict(family="Inter, sans-serif", color="#393449"),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(category_sales, use_container_width=True, hide_index=True)
        else:
            st.info("No category data is available.")

    with tab3:
        st.subheader("Monthly Performance")
        monthly = (
            clean_df.groupby("Month", as_index=False)
            .agg(
                Revenue=("Revenue", "sum"),
                Units_Sold=("Quantity", "sum"),
                Orders=("Order ID", "nunique")
            )
            .sort_values("Month")
        )
        if not monthly.empty:
            fig = px.line(
                monthly, x="Month", y="Revenue", markers=True,
                title="Monthly Revenue",
                labels={"Month": "Month", "Revenue": "Revenue (₹)"}
            )
            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                margin=dict(l=12, r=12, t=55, b=12),
                font=dict(family="Inter, sans-serif", color="#393449"),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(monthly, use_container_width=True, hide_index=True)
        else:
            st.info("No monthly data is available.")


def page_report(clean_df: pd.DataFrame, source_name: str):
    """Provide cleaned data and summary reports for download."""
    st.title("📄 Sales Reports")
    st.caption(f"Create downloadable reports from: {source_name}")

    total_revenue = float(clean_df["Revenue"].sum())
    total_orders = int(clean_df["Order ID"].nunique())
    average_order_value = total_revenue / total_orders if total_orders else 0

    summary = pd.DataFrame({
        "Metric": [
            "Source file", "Total Revenue", "Total Orders",
            "Average Order Value", "Unique Products", "Total Units Sold",
            "First Order Date", "Last Order Date"
        ],
        "Value": [
            source_name, total_revenue, total_orders,
            average_order_value, clean_df["Product"].nunique(),
            clean_df["Quantity"].sum(),
            clean_df["Date"].min().date(),
            clean_df["Date"].max().date()
        ]
    })

    st.subheader("Report Summary")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Download")
    st.download_button(
        "⬇️ Download cleaned sales data (CSV)",
        data=clean_df.to_csv(index=False).encode("utf-8"),
        file_name="salessense_cleaned_sales.csv",
        mime="text/csv"
    )

    try:
        excel_buffer = io.BytesIO()
        monthly = (
            clean_df.groupby("Month", as_index=False)["Revenue"]
            .sum()
            .sort_values("Month")
        )
        products = (
            clean_df.groupby("Product", as_index=False)["Revenue"]
            .sum()
            .sort_values("Revenue", ascending=False)
        )
        categories = (
            clean_df.groupby("Category", as_index=False)["Revenue"]
            .sum()
            .sort_values("Revenue", ascending=False)
        )

        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            summary.to_excel(writer, sheet_name="Summary", index=False)
            clean_df.to_excel(writer, sheet_name="Cleaned Data", index=False)
            monthly.to_excel(writer, sheet_name="Monthly Sales", index=False)
            products.to_excel(writer, sheet_name="Product Sales", index=False)
            categories.to_excel(writer, sheet_name="Category Sales", index=False)

        st.download_button(
            "⬇️ Download complete Excel report",
            data=excel_buffer.getvalue(),
            file_name="salessense_sales_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    except ImportError:
        st.warning(
            "Excel export needs openpyxl. Install it with: pip install openpyxl"
        )


# ----------------------------------------------------------------------
# 6. MAIN APP
# ----------------------------------------------------------------------
def main():
    st.sidebar.title("📊 SalesSense")
    st.sidebar.caption("Smart Sales Analytics Dashboard")

    page = st.sidebar.radio("Navigate", PAGES, index=PAGES.index(DEFAULT_PAGE))
    st.sidebar.divider()

    uploaded = st.sidebar.file_uploader("Upload your sales CSV", type=["csv"])
    raw_df, source_name = load_data(uploaded)
    if raw_df is None:
        st.stop()
    if uploaded is None:
        st.sidebar.info("Showing the sample dataset. Upload your own CSV to replace it.")

    mapping = column_mapping_ui(raw_df, source_name)
    problems = validate_mapping(mapping)
    if problems:
        st.title("Almost there")
        for problem in problems:
            st.warning(problem)
        st.write("Open **Column mapping** in the sidebar and pick the right columns.")
        st.stop()

    clean_df, log_df = clean_data(raw_df, mapping)
    if clean_df.empty:
        st.error("After cleaning, no usable rows were left. Check your column mapping.")
        st.stop()

    if page == "🏠 Overview":
        page_overview(clean_df, source_name)
    elif page == "📈 Analysis":
        page_analysis(clean_df)
    elif page == "🧹 Data & Cleaning":
        page_data_cleaning(raw_df, clean_df, log_df, source_name)
    else:
        page_report(clean_df, source_name)


if __name__ == "__main__":
    main()