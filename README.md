# KOSPI Stock Analysis & Price Direction Prediction

End-to-end pipeline for Korean stock market analysis using technical indicators and machine learning. Fetches OHLCV data from Yahoo Finance (KRX-listed tickers), computes 12 technical indicators, and trains an XGBoost classifier to predict next-day price direction. **Result: it does not beat always predicting "Up"** (see Results).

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

The dates are fixed (`START`, `END`) so the results below can be re-run. Change them or `TICKER` for other data:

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
- **Scaling:** StandardScaler fitted on the training part only

> Note: compare accuracy with the share of "Up" days in the test period, not with 50%.

## Visualizations

### Technical Analysis Dashboard
![Technical Analysis](images/technical_analysis.png)
*Samsung Electronics (005930.KS) — candlestick + Bollinger Bands + SMA 20/60 (top), MACD histogram (middle), RSI with overbought/oversold zones (bottom)*

### XGBoost Feature Importance
![Feature Importance](images/feature_importance.png)
*Every feature lands between 7% and 10%: no indicator stands out*

## Results

Samsung Electronics (005930.KS), 2024-03-06 to 2026-03-06, last 20% (85 trading days) held out in time order:

| | Accuracy |
|---|---|
| XGBoost | 49.4% to 51.8%, depending on the run |
| Always predict "Up" | **58.8%** |

- **The model does not beat the simplest baseline.** These 12 indicators gave no usable next-day signal here.
- The score is not stable. Prices from Yahoo Finance differ by tiny rounding amounts between downloads, and that alone flips one or two of the 85 predictions (seen so far: 49.4%, 50.6%, 51.8%).
- An earlier version counted the final day as "Down" although its next day was unknown (49.4% vs 57.6%). That row is now dropped.
- One stock and one 85-day test window is too little to say anything about markets in general.

---

*Developed from a Korean stock data scraping prototype; rebuilt on yfinance.*
