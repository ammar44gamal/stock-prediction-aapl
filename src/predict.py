# src/predict.py
from .utils import load_data, scale_data, plot_predictions
import numpy as np
from tensorflow.keras.models import load_model # type: ignore
import joblib
import pandas as pd

# ===== Load data & model =====
df = load_data('data/aapl.csv')
prices = df['Close'].values

model = load_model('src/stock_model.h5')
scaler = joblib.load('src/scaler.save')

# ===== Prepare last 60 days for prediction =====
SEQ_LENGTH = 60
scaled_prices, _ = scale_data(prices)
last_60_days = scaled_prices[-SEQ_LENGTH:]

# Predict next 30 days
predictions = []
current_seq = last_60_days.copy()

for _ in range(30):
    x_input = np.reshape(current_seq, (1, SEQ_LENGTH, 1))
    pred_scaled = model.predict(x_input, verbose=0)[0][0]
    predictions.append(pred_scaled)
    # Update sequence
    current_seq = np.append(current_seq[1:], pred_scaled)


# Inverse scale predictions
predictions = scaler.inverse_transform(np.array(predictions).reshape(-1,1)).flatten()

# ===== Plot =====
plot_predictions(df['Date'], prices, predictions)