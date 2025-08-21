# src/utils.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# =========================
# Load CSV data safely
# =========================
def load_data(file_path):
    """
    Loads CSV stock data and ensures numeric Close values.
    """
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    
    # Ensure 'Close' column is numeric, drop invalid rows
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
    df = df.dropna(subset=['Close'])
    
    return df

# =========================
# Scale data to 0-1 range
# =========================
def scale_data(data):
    """
    Scales 1D numpy array data using MinMaxScaler.
    Returns scaled data and scaler object.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(data.reshape(-1, 1))
    return scaled, scaler

# =========================
# Create sequences for LSTM
# =========================
def create_sequences(data, seq_length):
    """
    Converts scaled data into sequences of length seq_length for LSTM.
    """
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

# =========================
# Plot predictions
# =========================
def plot_predictions(dates, real_prices, predicted_prices):
    """
    Plots last 90 days of real stock prices (blue) and next 30 days predicted prices (red),
    with the red line starting from the last blue point for smooth continuation.
    """
    plt.figure(figsize=(12,6))
    
    # Last 90 days real prices
    plt.plot(dates[-90:], real_prices[-90:], color='blue', label='Real Price (Last 90 Days)')
    
    # Smooth red line starting from last blue point
    red_line = np.concatenate([[real_prices[-1]], predicted_prices])
    pred_dates = pd.date_range(dates.iloc[-1], periods=len(red_line))
    plt.plot(pred_dates, red_line, color='red', label='Predicted Price (Next 7 Days)')
    
    plt.title("AAPL Stock Price Prediction")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True)
    plt.show()