# AI-Powered Demand Forecasting and Planning System

A machine learning project that forecasts daily product sales across retail stores and translates the forecasts into actionable demand planning insights through an interactive Streamlit dashboard.

## Project objective

The project compares statistical baselines and machine learning regressors, selects an effective multi-step forecasting strategy, and generates demand estimates for the next 90 days at the store-item level. The resulting forecasts support product prioritization, distribution planning, and weekly and monthly demand analysis.

## Dataset

The project uses Kaggle's **Store Item Demand Forecasting Challenge** dataset.

| Property | Value |
|---|---|
| Historical period | January 2013 – December 2017 |
| Historical observations | 913,000 |
| Stores | 10 |
| Products | 50 |
| Store-item combinations | 500 |
| Original columns | date, store, item, sales |
| Forecast period | January 1 – March 31, 2018 |
| Forecast horizon | 90 days |
| Forecast observations | 45,000 |

The dataset is not included in the repository. Obtain the original train and test files from the dataset provider, subject to its terms.

## Methodology

1. Exploratory data analysis: distributions, outliers, correlations, ABC and XYZ analyses.
2. Time series analysis: trends, weekly and annual seasonality, and autocorrelation.
3. Feature engineering: calendar variables, cyclical encodings, lagged sales, rolling means and standard deviations.
4. Baseline forecasting: naive, seasonal naive, and moving-average forecasts.
5. Regression modeling: simple linear, multiple linear, polynomial regression, SVR, decision tree, random forest, and XGBoost.
6. Chronological validation and expanding-window cross-validation, with recursive forecasting to avoid using future actual sales as input.
7. Feature importance, feature ablation, and hyperparameter optimization, including random search.
8. Comparison of recursive and pooled direct forecasting strategies.
9. Final model refit, 90-day forecast generation, and empirical prediction intervals.
10. Interactive demand planning and visualization.

The final model uses **XGBoost with recursive forecasting and 24 features**, including 364- and 365-day sales lags and annual sine/cosine encodings.

## Model evaluation

The original validation period is October 1 – December 31, 2017 (92 days, 46,000 observations). Model selection and tuning also use historical expanding-window validation folds. Lower MAE, RMSE and SMAPE are better; higher R² is better.

Selected results from the initial comparison:

| Model | MAE | RMSE | SMAPE (%) | R² |
|---|---:|---:|---:|---:|
| XGBoost | 6.109 | 7.924 | 12.777 | 0.923 |
| Decision Tree | 7.833 | 10.303 | 15.832 | 0.869 |
| Random Forest | 8.016 | 10.320 | 16.434 | 0.869 |
| Polynomial Regression | 8.857 | 11.670 | 18.682 | 0.832 |
| SVR | 8.902 | 11.334 | 18.847 | 0.842 |
| 28-day Moving Average | 11.897 | 15.577 | 22.473 | 0.701 |

The initial XGBoost reduced SMAPE by approximately 43.15% relative to the best evaluated baseline.

For the final forecasting strategy comparison, the estimated overall validation SMAPE was **12.505% for recursive XGBoost** versus **12.767% for pooled direct XGBoost**. These values are reconstructed from the reported horizon-level results, weighted by the number of days in each horizon group, so small differences due to rounding are possible. The selected recursive strategy performed better on all four evaluated horizon groups.

The validation period has been used in model development and selection; these values are not independent test scores. Actual 2018 test sales are unavailable in the supplied test data.

## Dashboard

The local Streamlit application includes:

- **Overview:** forecast KPIs, historical and projected sales, individual store-item empirical prediction intervals.
- **Demand Planning:** daily, weekly and monthly forecast totals, monthly store-item planning tables, downloadable CSVs.
- **Product Analysis:** store and product rankings, expected year-over-year growth, demand growth heatmaps, ABC-XYZ classification.
- **Model Performance:** evaluation metrics and comparisons of the tested models.



### Dashboard Screenshots

#### Overview
![Dashboard Overview](screenshots/overview.png)

#### Forecast Uncertainty
![Prediction Interval](screenshots/prediction_interval.png)

#### Demand Planning
![Demand Planning](screenshots/demand_planning.png)

#### Product Analysis
![Product Analysis](screenshots/product_analysis.png)

#### Model Performance
![Model Performance](screenshots/model_performance.png)

## Project structure

```text
demand_planning/
├── .streamlit/
│   └── config.toml
├── eda.ipynb
├── time_series_analysis.ipynb
├── feature_engineering.ipynb
├── baseline_forecasting.ipynb
├── model_training.ipynb
├── model_comparison.ipynb
├── forecast_analysis.ipynb
├── dashboard.py
├── forecast.py
├── requirements.txt
└── README.md
```

Local inputs and generated outputs are kept separately:

- `train.csv`, `test.csv` (or under `data/`, depending on the notebook paths)
- `models/final_xgboost.joblib`: fitted pipeline, feature metadata and latest 365-day sales history
- `results/`: validation predictions, forecast CSVs, residuals, and planning reports

Hyperparameter tuning and advanced model development are included in `model_training.ipynb`, not a separate notebook.

## Setup and reproduction

Python 3.12 was used during development.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\activate` instead.

Download the original training and test CSV files and adjust any absolute or relative file paths inside the notebooks to match your local project. In VS Code, select the project virtual environment as the notebook kernel.

Run the notebooks in the order listed above to regenerate validation predictions, the trained model, the final forecast and the analysis outputs. EDA and time series analysis are exploratory; the trained-model and analysis notebooks create the artifacts consumed by the dashboard. Ensure the `models/` and `results/` files have been regenerated before running the standalone scripts.

### Generate forecasts without retraining

```bash
python forecast.py --days 90
```

This loads the local, trusted model artifact and saves `results/generated_forecast.csv`. To compare these predictions with the original notebook forecast, run:

```bash
python forecast.py --days 90 --verify
```

Forecasts begin after the last actual date stored in the model artifact. Updating the forecast origin requires a new actual sales history. The standalone script does not update the dashboard input automatically.

### Launch the dashboard

```bash
python -m streamlit run dashboard.py
```

The dashboard reads the historical sales data and `results/forecast_with_intervals.csv` (or `results/final_forecast.csv` when the interval file is unavailable). It uses saved model comparisons, validation predictions and residuals where available.

## Technologies

Python, pandas, NumPy, scikit-learn, XGBoost, statsmodels, Matplotlib, Seaborn, Plotly, Streamlit, Joblib, Jupyter Notebook and VS Code.

## Limitations and future work

- Historical sales are used as a proxy for demand; inventory availability, prices, promotions and stockouts are not provided.
- Forecast errors can accumulate in recursive predictions.
- Empirical prediction intervals are based on observed validation residuals and do not guarantee nominal coverage or simultaneous coverage across products.
- The available data does not support calculating operational reorder quantities or optimal safety stock without additional inventory, lead-time and cost information.
- The dashboard is designed for local analysis, not a production-deployed inventory management service.
- A future extension could incorporate newer sales data, additional exogenous features, more independent evaluation windows and inventory planning constraints.
