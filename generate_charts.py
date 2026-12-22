"""Generate visualization PNGs for kospi-stock-prediction."""
import os
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

os.makedirs('images', exist_ok=True)

# ── Fetch data ──────────────────────────────────────────────────────────────
TICKER = '005930.KS'  # Samsung Electronics
START, END = '2024-03-06', '2026-03-07'  # fixed so the README numbers can be re-run (END is exclusive)
print(f'Downloading {TICKER} ({START} to {END})...')
stock = yf.Ticker(TICKER)
df = stock.history(start=START, end=END)
df.index = pd.to_datetime(df.index).tz_localize(None)
df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
print(f'Rows: {len(df)}')

# ── Technical indicators ───────────────────────────────────────────────────
df['SMA_20'] = df['Close'].rolling(20).mean()
df['SMA_60'] = df['Close'].rolling(60).mean()
df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
df['MACD']   = df['EMA_12'] - df['EMA_26']
df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
df['MACD_hist']   = df['MACD'] - df['MACD_signal']

delta = df['Close'].diff()
gain  = delta.where(delta > 0, 0)
loss  = -delta.where(delta < 0, 0)
df['RSI'] = 100 - (100 / (1 + gain.ewm(com=13, adjust=False).mean()
                               / loss.ewm(com=13, adjust=False).mean()))

df['BB_mid']   = df['Close'].rolling(20).mean()
df['BB_std']   = df['Close'].rolling(20).std()
df['BB_upper'] = df['BB_mid'] + 2 * df['BB_std']
df['BB_lower'] = df['BB_mid'] - 2 * df['BB_std']
df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_mid']
df['BB_pct']   = (df['Close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'])
df['Vol_MA20']  = df['Volume'].rolling(20).mean()
df['Vol_ratio'] = df['Volume'] / df['Vol_MA20']
df['Return_1d']  = df['Close'].pct_change(1)
df['Return_5d']  = df['Close'].pct_change(5)
df['Return_20d'] = df['Close'].pct_change(20)

df.dropna(inplace=True)

# Use last 120 trading days for clean charts
df_plot = df.tail(120).copy()

# ── Chart 1: Candlestick + Bollinger Bands + MAs ──────────────────────────
print('Generating price chart...')
fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(3, 1, height_ratios=[3, 1, 1], hspace=0.06)

ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharex=ax1)
ax3 = fig.add_subplot(gs[2], sharex=ax1)

x = np.arange(len(df_plot))
dates = df_plot.index

# Candlesticks
for i, (idx, row) in enumerate(df_plot.iterrows()):
    color = '#38A169' if row['Close'] >= row['Open'] else '#E53E3E'
    ax1.plot([i, i], [row['Low'], row['High']], color=color, linewidth=0.8, zorder=2)
    ax1.bar(i, abs(row['Close'] - row['Open']),
            bottom=min(row['Open'], row['Close']),
            color=color, width=0.7, zorder=3)

# MAs and Bollinger Bands
ax1.plot(x, df_plot['SMA_20'].values, color='royalblue', linewidth=1.5, label='SMA 20', zorder=4)
ax1.plot(x, df_plot['SMA_60'].values, color='darkorange', linewidth=1.5, label='SMA 60', zorder=4)
ax1.fill_between(x, df_plot['BB_upper'].values, df_plot['BB_lower'].values,
                 alpha=0.12, color='gray')
ax1.plot(x, df_plot['BB_upper'].values, '--', color='gray', linewidth=0.9, label='BB ±2σ')
ax1.plot(x, df_plot['BB_lower'].values, '--', color='gray', linewidth=0.9)

ax1.set_ylabel('Price (KRW)', fontsize=12, labelpad=8)
ax1.set_title(f'{TICKER} — Samsung Electronics\nCandlestick + Bollinger Bands + Moving Averages (last 120 days)',
              fontsize=15, fontweight='bold', pad=12)
ax1.legend(fontsize=10, loc='upper left', framealpha=0.9)
ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}K'))
ax1.spines[['top', 'right']].set_visible(False)
ax1.tick_params(axis='x', labelbottom=False)

# MACD
colors_macd = ['#38A169' if v >= 0 else '#E53E3E' for v in df_plot['MACD_hist']]
ax2.bar(x, df_plot['MACD_hist'].values, color=colors_macd, alpha=0.7, width=0.8)
ax2.plot(x, df_plot['MACD'].values, color='royalblue', linewidth=1.2, label='MACD')
ax2.plot(x, df_plot['MACD_signal'].values, color='darkorange', linewidth=1.2, label='Signal')
ax2.axhline(0, color='gray', linewidth=0.7, linestyle='--')
ax2.set_ylabel('MACD', fontsize=11)
ax2.legend(fontsize=9, loc='upper left', framealpha=0.9)
ax2.spines[['top', 'right']].set_visible(False)
ax2.tick_params(axis='x', labelbottom=False)

# RSI
ax3.plot(x, df_plot['RSI'].values, color='purple', linewidth=1.5)
ax3.axhline(70, color='#E53E3E', linestyle='--', linewidth=1, alpha=0.7, label='Overbought (70)')
ax3.axhline(30, color='#38A169', linestyle='--', linewidth=1, alpha=0.7, label='Oversold (30)')
ax3.fill_between(x, df_plot['RSI'].values, 70,
                 where=df_plot['RSI'].values > 70, alpha=0.15, color='#E53E3E')
ax3.fill_between(x, df_plot['RSI'].values, 30,
                 where=df_plot['RSI'].values < 30, alpha=0.15, color='#38A169')
ax3.set_ylabel('RSI (14)', fontsize=11)
ax3.set_ylim(0, 100)
ax3.legend(fontsize=9, loc='upper left', framealpha=0.9)
ax3.spines[['top', 'right']].set_visible(False)

# X-axis ticks (monthly)
tick_positions = []
tick_labels = []
prev_month = None
for i, d in enumerate(dates):
    if d.month != prev_month:
        tick_positions.append(i)
        tick_labels.append(d.strftime('%b %Y'))
        prev_month = d.month
ax3.set_xticks(tick_positions)
ax3.set_xticklabels(tick_labels, fontsize=9, rotation=20, ha='right')
ax3.set_xlabel('Date', fontsize=12, labelpad=8)

plt.savefig('images/technical_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print('✓ technical_analysis.png')

# ── Chart 2: Feature Importance ───────────────────────────────────────────
print('Training XGBoost for feature importance...')
FEATURES = ['SMA_20', 'SMA_60', 'MACD', 'MACD_signal', 'MACD_hist',
            'RSI', 'BB_width', 'BB_pct', 'Vol_ratio',
            'Return_1d', 'Return_5d', 'Return_20d']

df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
model_df = df[FEATURES + ['Target']].iloc[:-1]  # the last day has no next day yet
X = model_df[FEATURES]
y = model_df['Target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8,
                      eval_metric='logloss', random_state=42)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
acc = accuracy_score(y_test, y_pred)
print(f'Test Accuracy: {acc:.4f} on {len(y_test)} days | always Up: {y_test.mean():.4f}')

importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()

FEAT_LABELS = {
    'SMA_20': 'SMA (20)', 'SMA_60': 'SMA (60)',
    'MACD': 'MACD', 'MACD_signal': 'MACD Signal', 'MACD_hist': 'MACD Histogram',
    'RSI': 'RSI (14)', 'BB_width': 'Bollinger Width', 'BB_pct': 'BB %B',
    'Vol_ratio': 'Volume Ratio', 'Return_1d': '1-Day Return',
    'Return_5d': '5-Day Return', 'Return_20d': '20-Day Return'
}
importance.index = [FEAT_LABELS.get(i, i) for i in importance.index]

fig, ax = plt.subplots(figsize=(11, 7))
n = len(importance)
colors_bar = ['#2B6CB0' if i >= n - 4 else '#718096' for i in range(n)]
bars = ax.barh(importance.index, importance.values, color=colors_bar,
               edgecolor='white', linewidth=0.8, height=0.68)

for bar, val in zip(bars, importance.values):
    ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', fontsize=10)

ax.set_xlabel('Feature Importance (XGBoost Gain)', fontsize=13, labelpad=10)
ax.set_title(f'XGBoost Feature Importance — {TICKER} Price Direction\n'
             f'(Test Accuracy: {acc:.1%} | blue = top 4 features)',
             fontsize=15, fontweight='bold', pad=15)
ax.set_xlim(0, importance.max() * 1.18)
ax.tick_params(axis='y', labelsize=11)
ax.tick_params(axis='x', labelsize=10)
ax.spines[['top', 'right']].set_visible(False)
ax.xaxis.grid(True, alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('images/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print('✓ feature_importance.png')

print('\nAll charts saved to images/')
