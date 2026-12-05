# Ex.No: 6               HOLT WINTERS METHOD
### DATASET: NVIDIA_STOCK

### Date: 05/12/2026
### NAME : Mithik jain G
### REGISTER NUMBER : 212224240087



### AIM:
To implement and evaluate the Holt-Winters Exponential Smoothing model in Python on the yahoo_stock dataset using Date as the time index and Volume as the target variable, including monthly resampling, time series decomposition, train-test evaluation, and future volume forecasting.
### ALGORITHM:
1. You import the necessary libraries
2. You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as
datetime, and perform some initial data exploration
3. You group the data by date and resample it to a monthly frequency (beginning of the month
4. You plot the time series data
5. You import the necessary 'statsmodels' libraries for time series analysis
6. You decompose the time series data into its additive components and plot them:
7. You calculate the root mean squared error (RMSE) to evaluate the model's performance
8. You calculate the mean and standard deviation of the entire sales dataset, then fit a Holt-
Winters model to the entire dataset and make future predictions
9. You plot the original sales data and the predictions
### PROGRAM:
```py
# step 1: Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose


# Step 2: Load NVIDIA dataset

data = pd.read_csv('NVIDIA_STOCK.csv')

# Remove extra Ticker and Date metadata rows
data = data.iloc[2:].copy()

# Rename Price column to Date
data.rename(columns={'Price': 'Date'}, inplace=True)

# Convert Date column into datetime
data['Date'] = pd.to_datetime(
    data['Date'],
    errors='coerce'
)

# Convert remaining columns into numeric values
for col in data.columns:
    if col != 'Date':
        data[col] = pd.to_numeric(
            data[col],
            errors='coerce'
        )

# Remove missing Date and Close values
data = data.dropna(subset=['Date', 'Close'])

# Sort data by date
data = data.sort_values('Date')

# Remove duplicate dates
data = data.drop_duplicates(subset=['Date'])

# Set Date as index
data.set_index('Date', inplace=True)

# Select closing stock price
X = data['Close'].astype(float)

# Display dataset information
print("Dataset Head:")
print(data.head())

print("\nDataset Information:")
print(data.info())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nTotal Observations:", len(X))


# Step 3: Explore and plot stock prices

plt.figure(figsize=(12, 5))

plt.plot(X, label='NVIDIA Closing Price')

plt.title('NVIDIA Stock Closing Price')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')

plt.legend()
plt.grid(True)
plt.show()


# Step 4: Check for seasonality

decomposition = seasonal_decompose(
    X,
    model='additive',
    period=252
)

decomposition.plot()
plt.suptitle(
    'NVIDIA Stock Price Seasonal Decomposition',
    y=1.02
)

plt.show()


# Scale the complete data for visualization

plot_scaler = MinMaxScaler()

scaled_plot = pd.Series(
    plot_scaler.fit_transform(
        X.values.reshape(-1, 1)
    ).flatten(),
    index=X.index
)

# Plot scaled data

plt.figure(figsize=(12, 5))

plt.plot(scaled_plot)

plt.title('Scaled NVIDIA Stock Price Data')
plt.xlabel('Date')
plt.ylabel('Scaled Stock Price')

plt.grid(True)
plt.show()


# Step 5: Split training and testing data

split = int(len(X) * 0.75)

train_raw = X.iloc[:split]
test_raw = X.iloc[split:]

print("\nTraining Observations:", len(train_raw))
print("Testing Observations:", len(test_raw))


# Step 6: Scale the data

scaler = MinMaxScaler()

train_scaled = scaler.fit_transform(
    train_raw.values.reshape(-1, 1)
).flatten() + 1

test_scaled = scaler.transform(
    test_raw.values.reshape(-1, 1)
).flatten() + 1

# Use integer indexes to avoid irregular trading-date
# frequency errors in Statsmodels

train_data = pd.Series(train_scaled)
test_data = pd.Series(test_scaled)


# Step 7: Create and train Holt-Winters model

model_add = ExponentialSmoothing(
    train_data,
    trend='add',
    seasonal=None,
    initialization_method='estimated'
).fit(optimized=True)

print("\nHolt-Winters Model Training Completed!")


# Step 8: Predict test data

test_predictions_add = model_add.forecast(
    steps=len(test_data)
)

# Convert predictions back to original scale

predictions = scaler.inverse_transform(
    (test_predictions_add.values - 1).reshape(-1, 1)
).flatten()

actual = test_raw.values


# Step 9: Visual evaluation

plt.figure(figsize=(12, 6))

plt.plot(
    train_raw,
    label='Training Data'
)

plt.plot(
    test_raw,
    label='Actual Test Data'
)

plt.plot(
    test_raw.index,
    predictions,
    label='Predictions',
    color='red'
)

plt.title('NVIDIA Stock Price - Visual Evaluation')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')

plt.legend()
plt.grid(True)
plt.show()


# Step 10: Evaluate the model

mae = mean_absolute_error(
    actual,
    predictions
)

mse = mean_squared_error(
    actual,
    predictions
)

rmse = np.sqrt(mse)

print("\nModel Performance Metrics")
print("-------------------------")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)


# Step 11: Create final model using complete data

final_scaler = MinMaxScaler()

scaled_data = final_scaler.fit_transform(
    X.values.reshape(-1, 1)
).flatten() + 1

# Use integer index for forecasting

scaled_series = pd.Series(scaled_data)

final_model = ExponentialSmoothing(
    scaled_series,
    trend='add',
    seasonal=None,
    initialization_method='estimated'
).fit(optimized=True)

print("\nFinal Model Training Completed!")


# Step 12: Forecast future stock prices

# Forecast 252 trading sessions (approximately one year)

forecast_steps = 252

final_predictions = final_model.forecast(
    steps=forecast_steps
)

# Convert predictions back to original stock price scale

future_values = final_scaler.inverse_transform(
    (final_predictions.values - 1).reshape(-1, 1)
).flatten()

# Generate future business-day dates

future_dates = pd.bdate_range(
    start=X.index[-1] + pd.offsets.BDay(1),
    periods=forecast_steps
)

future_series = pd.Series(
    future_values,
    index=future_dates
)


# Plot future predictions

plt.figure(figsize=(14, 6))

plt.plot(
    X,
    label='Historical NVIDIA Stock Prices'
)

plt.plot(
    future_series,
    label='Future Predictions',
    color='red'
)

plt.title(
    'Holt-Winters NVIDIA Stock Price Forecast'
)

plt.xlabel('Date')
plt.ylabel('Stock Price ($)')

plt.legend()
plt.grid(True)
plt.show()


# Display future forecast

print("\nNext 10 Forecasted Stock Prices:")
print(future_series.head(10))

print("\nLast 10 Forecasted Stock Prices:")
print(future_series.tail(10))


# Display final result

print("\n===================================")
print("NVIDIA STOCK FORECASTING COMPLETED")
print("===================================")

print("Total Observations:", len(X))
print("Training Data:", len(train_raw))
print("Testing Data:", len(test_raw))
print("Forecast Period:", forecast_steps, "Trading Sessions")

print("\nMAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))

```
### OUTPUT:


<img width="1012" height="470" alt="image" src="https://github.com/user-attachments/assets/33b61ffc-8ff9-472d-bd61-88ce3b5b06b7" />



<img width="630" height="494" alt="image" src="https://github.com/user-attachments/assets/281e8e48-98f2-499e-99d5-6c7f3788aad4" />



<img width="1008" height="470" alt="image" src="https://github.com/user-attachments/assets/9bed1f0e-d261-4af0-bb93-8134d216e687" />


<img width="293" height="123" alt="image" src="https://github.com/user-attachments/assets/932009e9-5ec9-4bc8-be25-1f11319ab360" />




TEST_PREDICTION

<img width="1012" height="547" alt="image" src="https://github.com/user-attachments/assets/e37589dd-02ed-4a5b-ad88-e2574385c30e" />


FINAL_PREDICTION

<img width="1166" height="547" alt="image" src="https://github.com/user-attachments/assets/ed4aec9f-f77b-4578-8777-61b214c17939" />







### RESULT:
Thus the program run successfully based on the Holt Winters Method model.
