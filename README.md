# Ex.No: 6               HOLT WINTERS METHOD
### Date: 04/12/2026
### Name: S.Harika
### Reg no: 212224240155
### Dataset: Tesla stock price
### S/W: Colab


# AIM: To run program on holt winters method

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
```

import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error




data = pd.read_csv('/content/INDIA VIX_minute.csv', parse_dates=['date'],index_col='date')

data.head()



# Ensure index is datetime
data.index = pd.to_datetime(data.index, errors='coerce')

# Drop rows where datetime parsing failed (if any)
data = data.dropna()

# Now resample monthly (month start)
data_monthly = data.resample('MS').sum()

print(data_monthly.head())
data_monthly.plot()
plt.show()




scaler = MinMaxScaler()
scaled_data = pd.Series(
    scaler.fit_transform(data_monthly['close'].values.reshape(-1, 1)).flatten(),
    index=data_monthly.index
)

scaled_data.plot()
plt.show()



import numpy as np
from sklearn.metrics import mean_squared_error

# Shifted scaled_data by +1 already
train_data = scaled_data[:int(len(scaled_data) * 0.8)]
test_data = scaled_data[int(len(scaled_data) * 0.8):]

model_add = ExponentialSmoothing(train_data, trend='add', seasonal='mul').fit()

# Forecast with aligned index
test_predictions_add = pd.Series(
    model_add.forecast(steps=len(test_data)),
    index=test_data.index
)

# Plot
ax = train_data.plot()
test_predictions_add.plot(ax=ax)
test_data.plot(ax=ax)
ax.legend(["train_data", "test_predictions_add","test_data"])
ax.set_title('Visual evaluation')

# RMSE
print("RMSE:", np.sqrt(mean_squared_error(test_data, test_predictions_add)))

# Variance and mean
print("Scaled variance sqrt, mean:", np.sqrt(scaled_data.var()), scaled_data.mean())





final_model = ExponentialSmoothing(
    data_monthly['close'],  # pick one column
    trend='add',
    seasonal='mul',
    seasonal_periods=12
).fit()

# Forecast for next year
final_predictions = final_model.forecast(steps=12)

# Plot
ax = data_monthly['close'].plot(label="data_monthly")
final_predictions.plot(ax=ax, label="final_predictions")
ax.legend()
ax.set_xlabel('Date')
ax.set_ylabel('Close Price')
ax.set_title('Prediction')


```

### OUTPUT:

<img width="710" height="596" alt="image" src="https://github.com/user-attachments/assets/7b2ff350-8643-4268-9d5c-d9d9fdab8df3" />

<img width="776" height="630" alt="image" src="https://github.com/user-attachments/assets/3a84464d-9edf-4ff0-9a32-7538344f864c" />

<img width="852" height="432" alt="image" src="https://github.com/user-attachments/assets/b67eaa68-7887-46eb-9cd9-5675887dcf7a" />

<img width="810" height="440" alt="image" src="https://github.com/user-attachments/assets/0d912290-2c9b-4765-86ea-f3d94ba22ec9" />




### RESULT:
Thus the program run successfully based on the Holt Winters Method model.
