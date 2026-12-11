# EX.NO.09        A project on Time series analysis on weather forecasting using ARIMA model 
### Date: 11-12-2026

### AIM:
To Create a project on Time series analysis on weather forecasting using ARIMA model in  Python and compare with other models.
### ALGORITHM:
1. Explore the dataset of weather 
2. Check for stationarity of time series time series plot
   ACF plot and PACF plot
   ADF test
   Transform to stationary: differencing
3. Determine ARIMA models parameters p, q
4. Fit the ARIMA model
5. Make time series predictions
6. Auto-fit the ARIMA model
7. Evaluate model predictions
### PROGRAM:
```

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# Read CSV
df = pd.read_csv("airline(1).csv")

print("GIVEN DATA:")
print(df.head())

# Clean passenger values
df.columns = df.columns.str.strip()

df["Airline passengers carried"] = (
    df["Airline passengers carried"]
    .astype(str)
    .str.replace(",", "", regex=False)
)

df["Airline passengers carried"] = pd.to_numeric(
    df["Airline passengers carried"], errors="coerce"
)

df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

df.dropna(
    subset=["Year", "Airline passengers carried"],
    inplace=True
)

# Group data by year
df = df.groupby("Year")["Airline passengers carried"].sum().reset_index()

df = df.sort_values("Year").reset_index(drop=True)

print("\nYEARLY AIRLINE PASSENGER DATA:")
print(df)

# Check observations
data = df["Airline passengers carried"]

if len(data) < 8:
    print("\nINSUFFICIENT DATA FOR ARIMA MODEL")

else:

    # Split data
    train_size = int(len(data) * 0.8)

    train_data = data.iloc[:train_size]
    test_data = data.iloc[train_size:]

    # ARIMA Model
    model = ARIMA(
        train_data.to_numpy(),
        order=(1, 1, 0)
    )

    fitted_model = model.fit()

    print("\nARIMA MODEL SUMMARY:")
    print(fitted_model.summary())

    # Forecast
    forecast = fitted_model.forecast(
        steps=len(test_data)
    )

    # Convert forecast to array
    forecast = np.asarray(forecast)

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(
            test_data.to_numpy(),
            forecast
        )
    )

    print("\nFORECASTED DATA:")
    print(forecast)

    print("\nROOT MEAN SQUARED ERROR:")
    print(rmse)

    # Plot actual vs predicted
    plt.figure(figsize=(10, 6))

    plt.plot(
        df["Year"].iloc[:train_size],
        train_data,
        label="Training Data",
        marker="o"
    )

    plt.plot(
        df["Year"].iloc[train_size:],
        test_data,
        label="Testing Data",
        marker="o"
    )

    plt.plot(
        df["Year"].iloc[train_size:],
        forecast,
        label="Forecasted Data",
        marker="o"
    )

    plt.xlabel("Year")
    plt.ylabel("Airline Passengers Carried")
    plt.title("ARIMA Forecasting for Airline Passengers")
    plt.legend()
    plt.grid()
    plt.show()
```
### OUTPUT:
<img width="813" height="738" alt="image" src="https://github.com/user-attachments/assets/c864e601-61f1-4921-976c-b7be4e1291f7" />
<img width="893" height="537" alt="image" src="https://github.com/user-attachments/assets/ac9f51e9-6a35-45b2-9fae-f8f4e6755871" />


### RESULT:
Thus the program run successfully based on the ARIMA model using python.
