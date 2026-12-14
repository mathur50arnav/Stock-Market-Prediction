from datetime import date
import pandas as pd
import yfinance as yf
from yahooquery import search
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

#user input for years
howmanyyears = int(input("How many years? > "))
today = date.today()
END_DATE = today.isoformat()
START_DATE = date(today.year - howmanyyears, today.month, today.day).isoformat()

#Getting user input for stock name i.e AMAZON, GOOGLE, etc
companyname = input("Enter Stock Name:- ")
result = search(companyname)
if result.get("quotes"):
    ticker = result["quotes"][0]["symbol"]
    #print(ticker)
else:
    print("Invalid Stock Name !")
    exit(1)
data = yf.download(ticker, start=START_DATE, end=END_DATE)

# Adding Date in the Scraped data
data.reset_index(inplace=True)
data['Date'] = pd.to_datetime(data.Date)

#Printing the first 50 rows of data
print(data.head(50))
print(f"Data: {data.shape}")

# Calculating EMA 50 and EMA 200
data['EMA_50'] = data['Close'].ewm(span=50, adjust=False).mean()
data['EMA_200'] = data['Close'].ewm(span=200, adjust=False).mean()

#Plotting High and low graph
plt.title('High vs Low')
plt.plot(data['Date'], data['Low'], label = "Low", color = "red")
plt.plot(data['Date'], data['High'], label = "High", color = "blue" )
plt.ylabel('Price(in USD)')
plt.xlabel('Time')
plt.legend()
plt.show()

#Plotting EMA 50 vs EMA 200
plt.title('EMA50 vs EMA200')
plt.plot(data['Date'], data['EMA_50'], label="EMA 50", color = "green" )
plt.plot(data['Date'], data['EMA_200'], label="EMA 200", color = "blue")
plt.plot(data['Date'], data['Close'], label="Close", color = "red")
plt.ylabel('Price (in USD)')
plt.xlabel("Time")
plt.legend()
plt.show()

# setting x and y for Random forest regressor model
x = data[['Open', 'High', 'Low', 'EMA_50', 'EMA_200', 'Volume']]
y = data['Close']

# train model
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2)
lr = LinearRegression()
lr.fit(x_train, y_train)
pr = lr.predict(x_test)

#Print Actual Results and Predicted Results
d = pd.DataFrame({'Actual_Price': y_test.squeeze(), 'Predicted_Price' : pr.squeeze()}) #.squeeze becz Y_test & pr were 2-D1
print(d.head(50))
print(d.describe())

#Plot Actual vs Predicted
plt.title("Actual Price vs Predicted Price")
plt.scatter(y_test,pr, color = 'blue', label = 'Predicted Price')
plt.plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max()], color = 'green', label = 'Actual Prices')
plt.ylabel('Closing Price(in USD)')
plt.xlabel('Volume')
plt.legend()
plt.show()
#error using mean absolute error
mse = mean_squared_error(y_test, pr)
print("Mean Squared Error: ", mse)