import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "results"
NAVY = "#142D4E"
CREAM = "#F7F3EB"
BEIGE = "#EAE1D3"
SAND = "#AE8557"
PLOT_BG = "#FFFCF7"
KEYS = ["date", "store", "item"]

st.set_page_config(page_title="Demand Planning System", page_icon="📊", layout="wide")


@st.cache_data
def read_csv(path, date_column=False):
    return pd.read_csv(path, parse_dates=["date"] if date_column else None)


def style_chart(fig, height=430, x_title=None, y_title=None):
    fig.update_layout(
        paper_bgcolor=CREAM,
        plot_bgcolor=PLOT_BG,
        font=dict(color=NAVY),
        height=height,
        margin=dict(l=12, r=15, t=55, b=15),
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend=dict(orientation="h", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor=BEIGE)
    fig.update_yaxes(gridcolor=BEIGE)
    return fig


def show_chart(fig):
    st.plotly_chart(fig, use_container_width=True)


def download_csv(df, label, filename, key):
    st.download_button(
        label, data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename, mime="text/csv", key=key,
    )


def metric_values(actual, predicted):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if len(a) == 0 or not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError("Invalid evaluation observations")
    err = a - p
    den = np.abs(a) + np.abs(p)
    total_variation = np.sum((a - a.mean()) ** 2)
    return {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "SMAPE": 200 * np.mean(np.divide(np.abs(err), den, out=np.zeros_like(err), where=den != 0)),
        "R2": 1 - np.sum(err ** 2) / total_variation if total_variation else np.nan,
    }


def abc_xyz_from_data(history, predictions):
    # ABC: forecast volume across ALL stores; XYZ: historical daily sales CV.
    abc = (predictions.groupby("item", as_index=False)["prediction"].sum()
           .rename(columns={"prediction": "Forecasted_Demand"})
           .sort_values("Forecasted_Demand", ascending=False))
    total = abc["Forecasted_Demand"].sum()
    abc["Demand_Share"] = 100 * abc["Forecasted_Demand"] / total if total > 0 else np.nan
    abc["Cumulative_Share"] = abc["Demand_Share"].cumsum()
    previous = abc["Cumulative_Share"].shift(1, fill_value=0)
    abc["ABC_Class"] = np.select([previous < 80, previous < 95], ["A", "B"], default="C")
    daily = history.groupby(["date", "item"], as_index=False)["sales"].sum()
    xyz = daily.groupby("item")["sales"].agg(["mean", "std"]).reset_index()
    xyz["CV"] = xyz["std"] / xyz["mean"].replace(0, np.nan)
    xyz["XYZ_Class"] = np.select(
        [xyz["CV"] <= .25, xyz["CV"] <= .5, xyz["CV"] > .5],
        ["X", "Y", "Z"], default="Undefined",
    )
    result = abc.merge(xyz, on="item", validate="one_to_one")
    result["ABC_XYZ_Class"] = result["ABC_Class"] + result["XYZ_Class"]
    previous_year = history.loc[history["date"].between("2017-01-01", "2017-03-31")]
    totals = previous_year.groupby("item")["sales"].sum().rename("Sales_2017")
    result = result.merge(totals, on="item", how="left", validate="one_to_one")
    result["Demand_Change"] = result["Forecasted_Demand"] - result["Sales_2017"]
    result["Growth_Rate"] = 100 * result["Demand_Change"] / result["Sales_2017"].replace(0, np.nan)
    return result


def load_model_comparison():
    # Use persisted metrics if available; otherwise evaluate saved validation predictions.
    summary_path = RESULTS / "model_comparison.csv"
    if summary_path.exists():
        table = read_csv(summary_path)
        if {"Model", "MAE", "RMSE", "SMAPE", "R2"}.issubset(table.columns):
            return table
    rows = []
    for name in ("baseline_predictions.csv", "ml_predictions.csv"):
        path = RESULTS / name
        if not path.exists():
            continue
        data = read_csv(path, date_column=True)
        if not {"Model", "sales", "prediction"}.issubset(data.columns):
            continue
        for model_name, group in data.groupby("Model"):
            rows.append({"Model": model_name, **metric_values(group["sales"], group["prediction"])})
    return pd.DataFrame(rows)


st.title("AI-Powered Demand Forecasting System")
st.caption("Store-Item Demand Planning | January – March 2018")

# Your train.csv is in the project root; data/train.csv is an alternative.
train_path = BASE_DIR / "train.csv"
if not train_path.exists():
    train_path = BASE_DIR / "data" / "train.csv"

forecast_path = RESULTS / "forecast_with_intervals.csv"
if not forecast_path.exists():
    forecast_path = RESULTS / "final_forecast.csv"

if not train_path.exists() or not forecast_path.exists():
    st.error("Missing historical or forecast CSV. Check train.csv and results/final_forecast.csv.")
    st.stop()

historical_sales = read_csv(train_path, date_column=True)
forecast = read_csv(forecast_path, date_column=True)
if not set(KEYS + ["sales"]).issubset(historical_sales.columns) or not set(KEYS + ["prediction"]).issubset(forecast.columns):
    st.error("Required date, store, item, sales or prediction columns are missing.")
    st.stop()
if forecast.empty or forecast.duplicated(KEYS).any() or not np.isfinite(forecast["prediction"]).all():
    st.error("Forecast must contain unique store-item-date rows and finite predictions.")
    st.stop()

has_intervals = {"Lower_Bound", "Upper_Bound"}.issubset(forecast.columns)

# Global filters
st.sidebar.header("Filters")
selected_store = st.sidebar.selectbox("Select Store", ["All"] + sorted(forecast["store"].unique().tolist()))
selected_item = st.sidebar.selectbox("Select Product", ["All"] + sorted(forecast["item"].unique().tolist()))

filtered_historical = historical_sales
filtered_forecast = forecast
if selected_store != "All":
    filtered_historical = filtered_historical[filtered_historical["store"] == selected_store]
    filtered_forecast = filtered_forecast[filtered_forecast["store"] == selected_store]
if selected_item != "All":
    filtered_historical = filtered_historical[filtered_historical["item"] == selected_item]
    filtered_forecast = filtered_forecast[filtered_forecast["item"] == selected_item]

if filtered_forecast.empty:
    st.warning("No forecasts found for this selection.")
    st.stop()

st.sidebar.metric("Forecast Records", f"{len(filtered_forecast):,}")
st.sidebar.divider()
st.sidebar.subheader("Forecast Information")
st.sidebar.markdown(
    "**Selected Model:** XGBoost\n\n"
    "**Strategy:** Recursive Forecasting\n\n"
    "**Features:** 24"
)
st.sidebar.caption(f"{forecast['date'].min():%d %b %Y} – {forecast['date'].max():%d %b %Y}")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Demand Planning", "Product Analysis", "Model Performance"])

# Shared YoY source, using the same quarter in both years.
previous_sales = filtered_historical[filtered_historical["date"].between("2017-01-01", "2017-03-31")].copy()

with tab1:
    total_demand = filtered_forecast["prediction"].sum()
    daily_demand = filtered_forecast.groupby("date")["prediction"].sum().mean()
    previous_total = previous_sales["sales"].sum()
    growth = 100 * (total_demand - previous_total) / previous_total if previous_total > 0 else np.nan

    cols = st.columns(4)
    cols[0].metric("Forecasted Demand", f"{total_demand:,.0f}")
    cols[1].metric("Average Daily Demand", f"{daily_demand:,.0f}")
    cols[2].metric("Expected YoY Growth", f"{growth:.2f}%" if np.isfinite(growth) else "N/A")
    cols[3].metric("Forecast Horizon", f"{filtered_forecast['date'].nunique()} Days")

    st.subheader("Historical and Forecasted Demand")
    historical_daily = (filtered_historical[filtered_historical["date"] >= "2017-01-01"]
                        .groupby("date", as_index=False)["sales"].sum())
    forecast_daily = filtered_forecast.groupby("date", as_index=False)["prediction"].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=historical_daily["date"], y=historical_daily["sales"],
                             mode="lines", name="Historical Sales", line=dict(color=NAVY, width=1.7)))

    show_interval = has_intervals and selected_store != "All" and selected_item != "All"
    if show_interval:
        interval = filtered_forecast.sort_values("date")
        fig.add_trace(go.Scatter(x=interval["date"], y=interval["Lower_Bound"],
                                 mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=interval["date"], y=interval["Upper_Bound"],
                                 mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(174,133,87,0.22)", name="90% empirical interval"))

    fig.add_trace(go.Scatter(x=forecast_daily["date"], y=forecast_daily["prediction"],
                             mode="lines", name="Forecasted Sales", line=dict(color=SAND, width=2.3)))
    fig.add_vline(x=forecast_daily["date"].min().to_pydatetime(), line_dash="dash", line_color="#82909D")
    style_chart(fig, height=480, x_title="Date", y_title="Daily Demand")
    fig.update_layout(hovermode="x unified")
    show_chart(fig)
    if show_interval:
        st.caption("Approximate empirical intervals based on validation residuals; coverage is not guaranteed.")
    elif has_intervals:
        st.caption("Select one store and one product to display individual prediction intervals.")
    else:
        st.caption("Prediction intervals are unavailable until forecast_with_intervals.csv is created.")

with tab2:
    st.subheader("Demand Planning")
    planning_period = st.radio("Select Planning Period", ["Daily", "Weekly", "Monthly"], horizontal=True, index=2)
    freq = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "MS"}[planning_period]
    planning_data = (filtered_forecast.groupby(pd.Grouper(key="date", freq=freq))
                     .agg(Forecasted_Demand=("prediction", "sum"), Day_Count=("date", "nunique"))
                     .reset_index())
    planning_data["Average_Daily_Demand"] = planning_data["Forecasted_Demand"] / planning_data["Day_Count"].replace(0, np.nan)
    plan_fig = px.bar(planning_data, x="date", y="Forecasted_Demand",
                      hover_data=["Average_Daily_Demand", "Day_Count"], color_discrete_sequence=[NAVY])
    show_chart(style_chart(plan_fig, x_title="Period", y_title="Forecasted Demand"))
    if planning_period == "Weekly":
        st.caption("Weeks end on Sunday. The final week contains only six forecast days.")
    st.dataframe(planning_data.round(2), use_container_width=True, hide_index=True)
    download_csv(planning_data, f"Download {planning_period} Demand Plan", f"{planning_period.lower()}_demand_plan.csv", "plan")

    st.divider()
    st.subheader("Store-Item Monthly Plan")
    monthly_plan = (filtered_forecast.groupby(["store", "item", pd.Grouper(key="date", freq="MS")])["prediction"]
                    .sum().unstack("date"))
    monthly_plan.columns = monthly_plan.columns.strftime("%Y-%m")
    monthly_plan["Total_Demand"] = monthly_plan.sum(axis=1)
    monthly_plan = monthly_plan.reset_index()
    st.dataframe(monthly_plan.round(2), use_container_width=True, hide_index=True)
    download_csv(monthly_plan, "Download Store-Item Monthly Plan", "store_item_demand_plan.csv", "monthly_plan")

    st.divider()
    st.subheader("Forecast Details")
    columns = KEYS + ["prediction"] + (["Lower_Bound", "Upper_Bound"] if has_intervals else [])
    details = filtered_forecast[columns]
    st.dataframe(details.round(2), use_container_width=True, hide_index=True)
    download_csv(details, "Download Forecast CSV", "demand_forecast.csv", "forecast_details")

with tab3:
    st.subheader("Product and Store Analysis")
    product_summary = filtered_forecast.groupby("item", as_index=False)["prediction"].sum().rename(columns={"prediction": "Demand"}).sort_values("Demand", ascending=False)
    store_summary = filtered_forecast.groupby("store", as_index=False)["prediction"].sum().rename(columns={"prediction": "Demand"}).sort_values("Demand", ascending=False)
    product_summary["item"] = product_summary["item"].astype(str)
    store_summary["store"] = store_summary["store"].astype(str)
    col1, col2 = st.columns(2)
    with col1:
        product_fig = px.bar(product_summary.head(10), x="Demand", y="item", orientation="h",
                             title="Top 10 Products", color_discrete_sequence=[NAVY])
        product_fig.update_yaxes(type="category", autorange="reversed")
        show_chart(style_chart(product_fig, x_title="Demand", y_title="Product"))
    with col2:
        store_fig = px.bar(store_summary, x="Demand", y="store", orientation="h",
                           title="Demand by Store", color_discrete_sequence=[SAND])
        store_fig.update_yaxes(type="category", autorange="reversed")
        show_chart(style_chart(store_fig, x_title="Demand", y_title="Store"))

    st.divider()
    st.subheader("Year-over-Year Demand Growth")
    monthly_actual = previous_sales.assign(Month=previous_sales["date"].dt.month).groupby("Month")["sales"].sum().rename("Actual_2017")
    monthly_predicted = filtered_forecast.assign(Month=filtered_forecast["date"].dt.month).groupby("Month")["prediction"].sum().rename("Forecast_2018")
    monthly_growth = pd.concat([monthly_actual, monthly_predicted], axis=1).reset_index()
    monthly_growth["Growth_Rate"] = 100 * (monthly_growth["Forecast_2018"] - monthly_growth["Actual_2017"]) / monthly_growth["Actual_2017"].replace(0, np.nan)
    monthly_growth["Month"] = monthly_growth["Month"].map({1: "January", 2: "February", 3: "March"})
    growth_fig = go.Figure([
        go.Bar(x=monthly_growth["Month"], y=monthly_growth["Actual_2017"], name="2017 Actual", marker_color=NAVY),
        go.Bar(x=monthly_growth["Month"], y=monthly_growth["Forecast_2018"], name="2018 Forecast", marker_color=SAND)
    ])
    growth_fig.update_layout(barmode="group")
    show_chart(style_chart(growth_fig, x_title="Month", y_title="Demand"))
    st.dataframe(monthly_growth.round(2), use_container_width=True, hide_index=True)
    st.caption("Growth is an estimate versus the previous year's same quarter, not realized 2018 growth.")

    # Store-item expected changes respect the sidebar filters.
    st.subheader("Growth by Store and Product")
    prev = previous_sales.groupby(["store", "item"])["sales"].sum().rename("Actual_2017")
    nxt = filtered_forecast.groupby(["store", "item"])["prediction"].sum().rename("Forecast_2018")
    growth_detail = pd.concat([prev, nxt], axis=1).reset_index()
    growth_detail["Demand_Change"] = growth_detail["Forecast_2018"] - growth_detail["Actual_2017"]
    growth_detail["Growth_Rate"] = 100 * growth_detail["Demand_Change"] / growth_detail["Actual_2017"].replace(0, np.nan)
    matrix = growth_detail.pivot(index="store", columns="item", values="Growth_Rate")
    if not matrix.empty:
        growth_heatmap = px.imshow(matrix, aspect="auto", color_continuous_scale="RdBu", color_continuous_midpoint=0,
                                   labels={"x": "Product", "y": "Store", "color": "YoY (%)"})
        show_chart(style_chart(growth_heatmap, height=370, x_title="Product", y_title="Store"))
    st.dataframe(growth_detail.sort_values("Growth_Rate", ascending=False).round(2), use_container_width=True, hide_index=True)
    download_csv(growth_detail, "Download Growth Analysis", "demand_growth.csv", "growth")

    st.divider()
    st.subheader("ABC-XYZ Product Classification")
    abc_path = RESULTS / "abc_xyz_demand_plan.csv"
    abc_xyz = read_csv(abc_path) if abc_path.exists() else abc_xyz_from_data(historical_sales, forecast)
    abc_required = {"item", "Forecasted_Demand", "CV", "ABC_Class", "XYZ_Class", "ABC_XYZ_Class", "Growth_Rate", "Demand_Change"}
    if not abc_required.issubset(abc_xyz.columns):
        abc_xyz = abc_xyz_from_data(historical_sales, forecast)

    # The classification describes all stores and is not recalculated per store filter.
    abc_matrix = pd.crosstab(abc_xyz["ABC_Class"], abc_xyz["XYZ_Class"]).reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0)
    abc_fig = px.imshow(abc_matrix, text_auto=True, color_continuous_scale=[CREAM, SAND, NAVY],
                        labels={"x": "XYZ Class", "y": "ABC Class", "color": "Products"}, aspect="auto")
    show_chart(style_chart(abc_fig, height=340, x_title="XYZ Class", y_title="ABC Class"))
    st.caption("Classification and matrix refer to product demand across all stores; the store filter does not change them.")
    selected_class = st.selectbox("Select ABC-XYZ Class", ["All"] + sorted(abc_xyz["ABC_XYZ_Class"].dropna().unique().tolist()))
    abc_filtered = abc_xyz
    if selected_class != "All":
        abc_filtered = abc_filtered[abc_filtered["ABC_XYZ_Class"] == selected_class]
    if selected_item != "All":
        abc_filtered = abc_filtered[abc_filtered["item"] == selected_item]
    abc_details = abc_filtered[["item", "Forecasted_Demand", "ABC_XYZ_Class", "CV", "Growth_Rate", "Demand_Change"]]
    st.dataframe(abc_details.round(2), use_container_width=True, hide_index=True)
    download_csv(abc_details, "Download ABC-XYZ Analysis", "abc_xyz_demand_plan.csv", "abc")

with tab4:
    st.subheader("Machine Learning Model Performance")
    st.caption("Global validation results (Oct–Dec 2017). Sidebar filters do not change these metrics.")

    residual_path = RESULTS / "validation_residuals.csv"
    final_metrics = None
    if residual_path.exists():
        validation = read_csv(residual_path, date_column=True)
        if {"sales", "prediction"}.issubset(validation.columns) and not validation.empty:
            final_metrics = metric_values(validation["sales"], validation["prediction"])

    model_comparison = load_model_comparison()
    if final_metrics is not None:
        final_row = pd.DataFrame([{"Model": "Final XGBoost (Recursive)", **final_metrics}])
        if not model_comparison.empty:
            model_comparison = model_comparison[model_comparison["Model"] != "Final XGBoost (Recursive)"]
        model_comparison = pd.concat([model_comparison, final_row], ignore_index=True)

    if model_comparison.empty:
        st.info("Save model_results to results/model_comparison.csv, or provide the original validation prediction CSV files.")
    else:
        selected_metric = st.selectbox("Select Performance Metric", ["SMAPE", "MAE", "RMSE", "R2"])
        sorted_models = model_comparison.dropna(subset=[selected_metric]).sort_values(selected_metric, ascending=selected_metric != "R2")
        if not sorted_models.empty:
            st.dataframe(sorted_models.round(3), use_container_width=True, hide_index=True)
            performance_fig = go.Figure(go.Bar(
                x=sorted_models[selected_metric], y=sorted_models["Model"], orientation="h",
                marker_color=[SAND] + [NAVY] * (len(sorted_models) - 1),
            ))
            performance_fig.update_yaxes(type="category", autorange="reversed")
            show_chart(style_chart(performance_fig, height=520, x_title=selected_metric, y_title="Model"))
            download_csv(sorted_models, "Download Model Comparison", "model_comparison.csv", "metrics")

    st.divider()
    st.subheader("Final Selected Model")
    st.success("XGBoost + Recursive Forecasting")
    if final_metrics is not None:
        cols = st.columns(4)
        for col, metric in zip(cols, ["MAE", "RMSE", "SMAPE", "R2"]):
            col.metric("R²" if metric == "R2" else metric, f"{final_metrics[metric]:.3f}" + ("%" if metric == "SMAPE" else ""))
        st.caption("Measured on pre-refit validation forecasts; not actual 2018 test performance.")
    else:
        st.info("Save results/validation_residuals.csv from the model_training notebook to display the final model's validation metrics.")
