import sys
import subprocess

# Install required packages
subprocess.check_call([
	sys.executable, "-m", "pip", "install",
	"pandas", "numpy", "scikit-learn", "matplotlib", "seaborn", "plotly", "prophet", "streamlit", "-q"
])

import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
import plotly.graph_objects as go

print("Packages installed successfully")

df = pd.read_csv(r"C:\Users\Text\OneDrive\Desktop\nifty50_eda_ready.csv")
print("Columns:", df.columns.tolist())
print(df.head())

# Find date and close columns
date_col = None
close_col = None

for col in df.columns:
    if 'date' in col.lower():
        date_col = col
    if 'close' in col.lower() or 'price' in col.lower():
        close_col = col

if date_col and close_col:
    # Prepare data for Prophet
    df_prophet = df[[date_col, close_col]].copy()
    df_prophet.columns = ['ds', 'y']
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds'])
    df_prophet = df_prophet.sort_values('ds')
    
    # Fit Prophet model
    model = Prophet()
    model.fit(df_prophet)
    
    # Make future forecast (30 days)
    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)
    
    print("\nForecast:")
    print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(30))
    
    # Plot with Plotly
    fig = go.Figure()
    
    # Add actual data
    fig.add_trace(go.Scatter(x=df_prophet['ds'], y=df_prophet['y'], 
                             mode='lines', name='Actual', line=dict(color='blue')))
    
    # Add forecast
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], 
                             mode='lines', name='Forecast', line=dict(color='red')))
    
    # Add confidence interval
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], 
                             fill=None, mode='lines', line_color='rgba(0,0,0,0)', 
                             showlegend=False))
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], 
                             fill='tonexty', mode='lines', line_color='rgba(0,0,0,0)',
                             name='Confidence Interval', fillcolor='rgba(255,0,0,0.2)'))
    
    fig.update_layout(title='NIFTY50 Forecast', xaxis_title='Date', yaxis_title='Price',
                      hovermode='x unified')
    fig.show()
    
    # Plot components
    print("\nPlotting model components...")
    model.plot_components(forecast)
    plt.show()
    
    # Calculate RMSE
    from sklearn.metrics import mean_squared_error
    import numpy as np
    
    # Align actual vs predicted
    actual = df_prophet['y'].values
    predicted = forecast['yhat'][:len(actual)].values
    
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    print(f"\nRMSE: {rmse:.2f}")
    
else:
    print(f"Date column: {date_col}, Close column: {close_col}")
    model = Prophet(
    changepoint_prior_scale=0.1,   # flexibility of trend
    seasonality_prior_scale=10,    # flexibility of seasonality
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False
)
model.fit(df)