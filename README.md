# Stock-Market-Prediction
 This project focuses on  the implementation of the Random Forest Regressor (RFR), a supervised ensemble learning  technique, for predicting stock prices based on historical data and technical indicators. 
 
The dataset utilized for this study consists of daily stock information such as Open, High, Low, 
Close, Volume, and computed indicators like Moving Averages, Relative Strength Index 
(RSI), and High-Low Spreads. These features were carefully preprocessed and engineered to 
enhance the model's learning capabilities. The Random Forest Regressor was chosen for its 
ability to handle non-linear data relationships, perform automatic feature selection, and reduce 
overfitting through the aggregation of multiple decision trees. 

Model performance was evaluated using standard regression metrics including Mean Absolute 
Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and R² 
Score. The RFR model demonstrated a strong predictive capability, achieving an R² score 
greater than 0.93 and a low RMSE, indicating a close alignment between the predicted and 
actual stock prices. Additionally, feature importance analysis revealed that recent price 
history and volume-based indicators were the most influential in determining future stock 
movements. 

The study validates the Random Forest Regressor as a practical and accurate tool for stock 
price forecasting. While the model performs well on historical data, the work also identifies 
limitations related to real-time volatility and external macroeconomic events not captured by 
technical indicators alone. As part of future work, the integration of sentiment analysis, real
time news feeds, and hybrid models combining deep learning techniques like LSTM or GRU 
could further improve predictive performance and adaptability in live trading environments.
