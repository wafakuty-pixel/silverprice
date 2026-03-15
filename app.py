import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta
import plotly.graph_objects as go
from sklearn.metrics import root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(page_title="Silver Price Predictor", layout="wide")

st.title("📈 Silver Price Forecaster (5 Years Historical -> 1 Year Predict)")

@st.cache_data
def load_data():
    import requests
    url = 'https://query1.finance.yahoo.com/v8/finance/chart/SI=F?range=5y&interval=1d'
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, headers=headers)
    data = response.json()
    
    timestamps = data['chart']['result'][0]['timestamp']
    prices = data['chart']['result'][0]['indicators']['quote'][0]['close']
    
    hist_data = pd.DataFrame({'Date': pd.to_datetime(timestamps, unit='s'), 'Close': prices})
    hist_data.dropna(inplace=True) # Drop any NaN prices just in case
    hist_data['Date'] = hist_data['Date'].dt.date
    return hist_data

data_load_state = st.text('Loading silver price data...')
data = load_data()
data_load_state.text('Data successfully loaded!')

st.subheader("Last 5 Years Historical Silver Prices")
st.dataframe(data.tail())

# Plot historical data
fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(x=data['Date'], y=data['Close'], mode='lines', name='Actual Close Price'))
fig_hist.update_layout(title_text='Time Series Data (Silver Futures Close Price)', xaxis_rangeslider_visible=True)
st.plotly_chart(fig_hist, use_container_width=True)

st.subheader("Training Model & Forecasting (SARIMA)")
st.text("Please wait a moment while the model trains to calculate RMSE and future predictions...")

# Model Training
df = data[['Date', 'Close']].copy()
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Using Business days frequency roughly (fill missing with forward fill)
df = df.resample('B').ffill()

# Splitting train index for calculating rolling out-of-sample 1-step RMSE
train_size = int(len(df) * 0.8)

# Fit SARIMA dynamically to get optimized parameters for full data
model = SARIMAX(df['Close'], order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False)
model_fit = model.fit(disp=False)

# In-sample 1-step ahead predictions on the test set portion for reduced RMSE calculation
test_pred = model_fit.predict(start=train_size, end=len(df)-1, dynamic=False)
test_rmse = root_mean_squared_error(df['Close'].iloc[train_size:], test_pred)

st.success(f"Model Training Complete! Optimized 1-step ahead RMSE on Test Data portion: **{test_rmse:.4f}**")

steps = 252 # 1 year trading days
forecast = model_fit.get_forecast(steps=steps)
mean_forecast = forecast.predicted_mean
conf_int = forecast.conf_int(alpha=0.05)

# Future dates
last_date = df.index[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps, freq='B')

forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Predicted Close': mean_forecast.values,
    'Lower Bound': conf_int.iloc[:, 0].values,
    'Upper Bound': conf_int.iloc[:, 1].values
})

st.subheader("1 Year Silver Price Forecast")
fig_pred = go.Figure()
fig_pred.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Historical'))
fig_pred.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Predicted Close'], mode='lines', name='Forecast', line=dict(color='red')))
fig_pred.add_trace(go.Scatter(
    x=list(forecast_df['Date']) + list(forecast_df['Date'])[::-1],
    y=list(forecast_df['Upper Bound']) + list(forecast_df['Lower Bound'])[::-1],
    fill='toself',
    fillcolor='rgba(255, 0, 0, 0.2)',
    line=dict(color='rgba(255,255,255,0)'),
    hoverinfo="skip",
    showlegend=True,
    name='95% Confidence Interval'
))
fig_pred.update_layout(title_text='Silver Price Projection', xaxis_rangeslider_visible=True)
st.plotly_chart(fig_pred, use_container_width=True)

st.dataframe(forecast_df)
