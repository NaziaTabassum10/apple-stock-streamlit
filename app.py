import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Load model and scaler
model = pickle.load(open("apple_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("📈 Apple Stock Price Prediction")
st.write("ARIMA-based 30 Days Forecast")

# Load dataset for visualization
df = pd.read_csv("AAPL.csv")
df['Date'] = pd.to_datetime(df['Date'])

# Show dataset
if st.checkbox("Show Dataset"):
    st.write(df.tail())

# Plot historical prices
st.subheader("Historical Adjusted Close Price")

plt.figure(figsize=(10,4))
plt.plot(df['Date'], df['Adj Close'])
plt.xlabel("Date")
plt.ylabel("Adj Close Price")
plt.title("Apple Stock Price Trend")
st.pyplot(plt)

# Forecast section
st.subheader("🔮 Next 30 Days Prediction")

if st.button("Predict"):
    forecast_scaled = model.forecast(steps=30)
    forecast = scaler.inverse_transform(
        np.array(forecast_scaled).reshape(-1,1)
    )

    forecast_df = pd.DataFrame({
        "Day": range(1,31),
        "Predicted Price": forecast.flatten()
    })

    st.write(forecast_df)

    # Plot forecast
    plt.figure(figsize=(8,4))
    plt.plot(forecast_df['Day'], forecast_df['Predicted Price'])
    plt.xlabel("Days Ahead")
    plt.ylabel("Price")
    plt.title("30-Day Price Forecast")
    st.pyplot(plt)
