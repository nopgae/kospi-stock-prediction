# KOSPI Stock Analysis & Price Direction Prediction

End-to-end pipeline for Korean stock market analysis using technical indicators and machine learning. Fetches live OHLCV data from Yahoo Finance (KRX-listed tickers), computes 12 technical indicators, and trains an XGBoost classifier to predict next-day price direction.

## Tech Stack

- **Language:** Python 3
- **Data:** yfinance (KRX / KOSPI stocks via Yahoo Finance)
- **ML:** XGBoost, scikit-learn (StandardScaler, train/test split, metrics)
- **Indicators:** pandas (SMA, EMA, MACD, RSI, Bollinger Bands — no extra library)
- **Visualization:** Plotly (interactive candlestick + MACD + RSI dashboard)

## Technical Indicators

| Indicator | Parameters | Purpose |
|---|---|---|
| SMA | 20-day, 60-day | Trend direction |
| EMA | 12-day, 26-day | MACD base |
| MACD | 12-26-9 | Momentum crossover signal |
| RSI | 14-period | Overbought / oversold |
| Bollinger Bands | 20-day, 2σ | Volatility bands + %B position |
| Volume ratio | MA20 | Unusual volume detection |
| Returns | 1d, 5d, 20d | Short/mid-term momentum |

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook stock_analysis.ipynb
```

Change the `TICKER` variable to any KRX-listed stock:

```python
TICKER = '005930.KS'   # Samsung Electronics (default)
TICKER = '000660.KS'   # SK Hynix
TICKER = '035420.KS'   # NAVER
TICKER = '005380.KS'   # Hyundai Motor
TICKER = '^KS11'       # KOSPI Index
```

## Model Details

- **Task:** Binary classification — predict if next-day close > today's close
- **Algorithm:** XGBoost (`n_estimators=200`, `max_depth=4`, `learning_rate=0.05`)
- **Split:** Chronological 80/20 (no shuffle — prevents data leakage)
- **Scaling:** StandardScaler applied to all features

> Note: Stock direction prediction is a hard problem. Accuracy above ~55% on held-out data is non-trivial given market efficiency.

## Visualizations

### Technical Analysis Dashboard
![Technical Analysis](images/technical_analysis.png)
*Samsung Electronics (005930.KS) — candlestick + Bollinger Bands + SMA 20/60 (top), MACD histogram (middle), RSI with overbought/oversold zones (bottom)*

### XGBoost Feature Importance
![Feature Importance](images/feature_importance.png)
*Return-based features (1d, 5d, 20d) dominate — short-term momentum carries more signal than smoothed trend indicators for next-day direction prediction*

## Relevance to Data Science / SCM Roles

- Time-series feature engineering mirrors demand forecasting feature construction
- Chronological train/test split — critical best practice for any time-series ML task
- XGBoost + StandardScaler pipeline applicable to tabular prediction tasks in supply chain (lead time prediction, demand classification)

---

*Developed from a Korean stock data scraping prototype; rebuilt with a stable data source and full ML pipeline.*
