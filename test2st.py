import streamlit as st
from datetime import date
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from yahooquery import search

# Page title
st.title("Stock Price Analysis & Prediction")

# User inputs
howmanyyears = st.slider("Select number of years", 1, 10, 3)
companyname = st.text_input("Enter Stock Name")

if companyname:
    result = search(companyname)
    if result.get("quotes"):
        ticker = result["quotes"][0]["symbol"]
    else:
        st.error("Invalid Stock Name!")
        st.stop()

    today = date.today()
    END_DATE = today.isoformat()
    START_DATE = date(today.year - howmanyyears, today.month, today.day).isoformat()

    data = yf.download(ticker, start=START_DATE, end=END_DATE)

    if data.empty:
        st.warning("No data found for the given ticker.")
    else:
        data.reset_index(inplace=True)
        data['Date'] = pd.to_datetime(data['Date'])
        data['EMA_50'] = data['Close'].ewm(span=50, adjust=False).mean()
        data['EMA_200'] = data['Close'].ewm(span=200, adjust=False).mean()

        # Display data
        st.subheader("Raw Data")
        st.write(data.head(50))

        # Plot High vs Low
        st.subheader("High vs Low Price")
        fig1, ax1 = plt.subplots()
        ax1.plot(data['Low'], label="Low", color="red")
        ax1.plot(data['High'], label="High", color="blue")
        ax1.set_ylabel('Price (USD)')
        ax1.set_xlabel('Time')
        ax1.set_title('High vs Low')
        ax1.legend()
        st.pyplot(fig1)

        # Plot EMA
        st.subheader("EMA50 vs EMA200")
        fig2, ax2 = plt.subplots()
        ax2.plot(data['EMA_50'], label="EMA 50", color="green")
        ax2.plot(data['EMA_200'], label="EMA 200", color="blue")
        ax2.plot(data['Close'], label="Close", color="red")
        ax2.set_ylabel('Price (USD)')
        ax2.set_xlabel('Time')
        ax2.set_title('Exponential Moving Averages')
        ax2.legend()
        st.pyplot(fig2)

        # Prediction
        x = data[['Open', 'High', 'Low', 'EMA_50', 'EMA_200', 'Volume']]
        y = data['Close']
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
        lr = LinearRegression()
        lr.fit(x_train, y_train)
        predictions = lr.predict(x_test)

        st.subheader("Predicted vs Actual Close Prices")
        d = pd.DataFrame({'Actual_Price': y_test.squeeze(), 'Predicted_Price': predictions.squeeze()})  # Using your original pr variable
        st.write(d.head(50))
        st.write(d.describe())

        # Error
        mae = mean_absolute_error(y_test, predictions)
        st.metric("Mean Absolute Error", f"{mae:.2f}")
