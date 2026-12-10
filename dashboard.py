
import streamlit as st
import pandas as pd
import plotly.express as px
from io import BytesIO


def find_column(df, possible_names):
    """Find a column using common column-name variations."""
    columns = {str(c).strip().lower(): c for c in df.columns}

    for name in possible_names:
        if name.lower() in columns:
            return columns[name.lower()]

    for name in possible_names:
        for normalized, original in columns.items():
            if name.lower() in normalized:
                return original

    return None


def render_dashboard(df):
    """Render the SalesSense Phase 4 analytics dashboard."""

    if df is None or df.empty:
        st.warning("Please upload a CSV file containing sales data.")
        return

    data = df.copy()

    # Detect common column names
    revenue_col = find_column(data, [
        "revenue", "sales", "total sales", "amount",
        "total amount", "price"
    ])

    date_col = find_column(data, [
        "date", "order date", "sales date", "purchase date"
    ])

    product_col = find_column(data, [
        "product", "product name", "item", "item name"
    ])

    category_col = find_column(data, [
        "category", "product category", "type"
    ])

    order_col = find_column(data, [
        "order id", "order_id", "transaction id", "invoice id"
    ])

    quantity_col = find_column(data, [
        "quantity", "qty", "units sold"
    ])

    if revenue_col is None:
        st.error(
            "A revenue/sales column was not detected. "
            "Please check your CSV column mapping."
        )
        st.write("Available columns:", list(data.columns))
        return

    # Clean revenue values
    data[revenue_col] = pd.to_numeric(
        data[revenue_col].astype(str).str.replace(
            r"[₹,$,\s]", "", regex=True
        ),
        errors="coerce"
    )

    data = data.dropna(subset=[revenue_col])

    if data.empty:
        st.warning("No valid sales values were found.")
        return

    total_revenue = data[revenue_col].sum()

    if order_col:
        total_orders = data[order_col].nunique()
    else:
        total_orders = len(data)

    average_order_value = (
        total_revenue / total_orders if total_orders else 0
    )

    total_products = (
        data[product_col].nunique()
        if product_col else 0
    )

    st.title("📊 SalesSense Analytics")
    st.caption("Your sales performance at a glance")

    # KPI Cards
    st.subheader("Business Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Revenue", f"₹{total_revenue:,.2f}")
    c2.metric("Total Orders", f"{total_orders:,}")
    c3.metric("Average Order Value", f"₹{average_order_value:,.2f}")
    c4.metric("Unique Products", f"{total_products:,}")

    st.divider()

    # Monthly Sales Trends
    st.subheader("📈 Monthly Revenue Trends")

    if date_col:
        data[date_col] = pd.to_datetime(
            data[date_col], errors="coerce"
        )

        dated_data = data.dropna(subset=[date_col]).copy()

        if not dated_data.empty:
            dated_data["Month"] = (
                dated_data[date_col].dt.to_period("M").astype(str)
            )

            monthly = (
                dated_data.groupby("Month")[revenue_col]
                .sum()
                .reset_index()
            )

            fig = px.line(
                monthly,
                x="Month",
                y=revenue_col,
                markers=True,
                title="Revenue Over Time",
                labels={revenue_col: "Revenue (₹)"}
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No valid dates available for monthly analysis.")
    else:
        st.info("Add a date column to your CSV for monthly trends.")

    st.divider()

    # Product Analysis
    st.subheader("🏆 Product Performance")

    if product_col:
        product_sales = (
            data.groupby(product_col)[revenue_col]
            .sum()
            .reset_index()
            .sort_values(revenue_col, ascending=False)
        )

        top_products = product_sales.head(10)

        fig = px.bar(
            top_products,
            x=product_col,
            y=revenue_col,
            title="Top 10 Products by Revenue",
            labels={revenue_col: "Revenue (₹)"}
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            product_sales,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No product column was detected.")

    st.divider()

    # Category Analysis
    st.subheader("🛍️ Category Analysis")

    if category_col:
        category_sales = (
            data.groupby(category_col)[revenue_col]
            .sum()
            .reset_index()
            .sort_values(revenue_col, ascending=False)
        )

        fig = px.pie(
            category_sales,
            names=category_col,
            values=revenue_col,
            hole=0.4,
            title="Revenue by Category"
        )

        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            category_sales,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No category column was detected.")

    st.divider()

    # Quantity Analysis
    if quantity_col:
        st.subheader("📦 Quantity Analysis")

        data[quantity_col] = pd.to_numeric(
            data[quantity_col], errors="coerce"
        )

        total_quantity = data[quantity_col].sum()

        st.metric("Total Units Sold", f"{total_quantity:,.0f}")

    # Download Report
    st.subheader("📥 Download Sales Report")

    csv_data = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Cleaned Sales Data",
        data=csv_data,
        file_name="salessense_sales_report.csv",
        mime="text/csv"
    )

    excel_buffer = BytesIO()

    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        data.to_excel(
            writer,
            index=False,
            sheet_name="Sales Report"
        )

    st.download_button(
        label="Download Excel Report",
        data=excel_buffer.getvalue(),
        file_name="salessense_sales_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
