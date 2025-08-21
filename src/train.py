# src/train.py
from .utils import load_data, scale_data, create_sequences
import numpy as np
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import LSTM, Dense # type: ignore
import joblib

# ===== Load & preprocess data =====
df = load_data('data/aapl.csv')
prices = df['Close'].values
scaled_prices, scaler = scale_data(prices)

# Save scaler for later
joblib.dump(scaler, 'src/scaler.save')

SEQ_LENGTH = 60
X, y = create_sequences(scaled_prices, SEQ_LENGTH)

# Reshape for LSTM [samples, time steps, features]
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# ===== Build LSTM model =====
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# ===== Train model =====
model.fit(X, y, epochs=20, batch_size=32, verbose=1)

# Save model
model.save('src/stock_model.h5')

print("✅ Training complete and model saved!")