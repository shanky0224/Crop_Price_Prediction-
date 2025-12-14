# train_model.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error as mae
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

print("--- Starting Random Forest Model Training (V12) ---")
print("--- Using fast Price/Arrival ratio and stable RF hyperparameters ---")


try:
    # Load Price Data
    price_df = pd.read_csv('bhopal_onion_prices.csv', skiprows=1)
    price_df.columns = price_df.columns.str.strip()
    price_df['date'] = pd.to_datetime(price_df['Price Date'], format='%d-%b-%y', errors='coerce')
    price_df.rename(columns={'Modal Price (Rs./Quintal)': 'price'}, inplace=True)
    price_df = price_df[['date', 'price']].copy()
    price_df = price_df[price_df['price'] > 0]
    price_df.dropna(inplace=True)

    # Load Weather Data
    weather_cols_to_use = ['time', 'temperature_2m (°C)']
    weather_df = pd.read_csv('bhopal_weather.csv', skiprows=3, usecols=weather_cols_to_use)
    weather_df.columns = weather_df.columns.str.strip()
    weather_df['time'] = pd.to_datetime(weather_df['time'], format='ISO8601', errors='coerce')
    weather_df['temperature_2m (°C)'] = pd.to_numeric(weather_df['temperature_2m (°C)'], errors='coerce')
    weather_df.set_index('time', inplace=True)
    daily_weather_df = weather_df.resample('D').agg({'temperature_2m (°C)': ['min', 'max']})
    daily_weather_df.columns = ['temp_min', 'temp_max']
    daily_weather_df.reset_index(inplace=True)
    daily_weather_df.rename(columns={'time': 'date'}, inplace=True)

    # Load and Process Arrivals Data
    arrivals_df = pd.read_csv('bhopal_onion_arrivals.csv', skiprows=1)
    arrivals_df.columns = arrivals_df.columns.str.strip()
    arrivals_df.columns = [col.replace(' (Rs./Quintal)', '').replace(' ', '_') for col in arrivals_df.columns]
    arrivals_df['date'] = pd.to_datetime(arrivals_df['Reported_Date'], format='%d-%b-%y', errors='coerce')
    arrivals_df.rename(columns={'Arrivals_(Tonnes)': 'quantity'}, inplace=True)
    arrivals_df['quantity'] = arrivals_df['quantity'] * 10  # Tonnes -> Quintals
    arrivals_df = arrivals_df[['date', 'quantity']].copy()
    arrivals_df.dropna(subset=['date', 'quantity'], inplace=True)

    # Merge all three datasets
    df = pd.merge(price_df, daily_weather_df, on='date', how='inner')
    df = pd.merge(df, arrivals_df, on='date', how='left')
    df['quantity'].fillna(0, inplace=True)
    df.sort_values('date', inplace=True)
    df.set_index('date', inplace=True)

    print("--- Data loaded and prepared successfully (V12) ---")

except FileNotFoundError as e:
    print("Error: Missing CSV file. Ensure 'bhopal_onion_prices.csv', 'bhopal_weather.csv', and 'bhopal_onion_arrivals.csv' exist.")
    print(f"Detail: {e}")
    exit()
except Exception as e:
    print(f"An error occurred during data preparation: {e}")
    exit()

df = df[pd.to_numeric(df['quantity'], errors='coerce').notnull()]
df = df[pd.to_numeric(df['price'], errors='coerce').notnull()]

plt.figure(figsize=(8,6))
plt.scatter(df['quantity'].astype(float), df['price'].astype(float), alpha=0.5)
plt.xlabel('Arrival Quantity (Quintals)')
plt.ylabel('Price (INR/quintal)')
plt.title('Scatter Plot: Price vs. Arrival Quantity')
plt.tight_layout()
plt.savefig('scatter_price_vs_arrival.png')
plt.close()


print('Scatter plot of Price vs. Arrival Quantity saved as scatter_price_vs_arrival.png')



df['month'] = df.index.month
df['year'] = df.index.year
df['day_of_week'] = df.index.dayofweek

# Price features
df['price_lag_1'] = df['price'].shift(1)
df['price_ma_30'] = df['price'].rolling(window=30).mean().shift(1)
df['price_volatility'] = df['price'].rolling(window=30).std().shift(1)

# Supply features
df['arrival_lag_1'] = df['quantity'].shift(1)
df['arrival_ma_7'] = df['quantity'].rolling(window=7).mean().shift(1)

# Fast causal ratio
df['price_arrival_ratio'] = df['price_lag_1'] / (df['arrival_ma_7'] + 1)

# Clean
df.dropna(inplace=True)
df.drop(columns=['quantity'], inplace=True)

print("\n--- Advanced Feature Engineering Complete (V12) ---")
print(df.head())


total_len = len(df)
train_end = int(total_len * 0.7)
val_end = int(total_len * 0.85)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

X_train = train_df.drop('price', axis=1)
y_train = train_df['price']
X_val = val_df.drop('price', axis=1)
y_val = val_df['price']
X_test = test_df.drop('price', axis=1)
y_test = test_df['price']

print(f"\nTraining set size: {len(X_train)}")
print(f"Validation set size: {len(X_val)}")
print(f"Testing set size: {len(X_test)}")

# --- 4. Train RandomForestRegressor (replaces XGBoost) ---
print("\n--- Training RandomForestRegressor (V12) ---")
rf = RandomForestRegressor(
    n_estimators=600,
    max_depth=12,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    n_jobs=-1,
    random_state=42
)
# Fit on train + val to utilize more data after choosing stable params
rf.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))


y_pred = rf.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print("\n--- Model Evaluation on UNSEEN Test Set (V12 RF) ---")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R²) Score: {r2:.2f}")


plt.figure(figsize=(14, 6))
plt.plot(test_df.index, y_test, label='Actual Price', linewidth=2)
plt.plot(test_df.index, y_pred, label='Predicted Price', linewidth=2, alpha=0.7)
plt.legend()
plt.title('Actual vs Predicted Prices (Test Set)')
plt.xlabel('Date')
plt.ylabel('Price (INR/quintal)')
plt.tight_layout()
plt.savefig('graph_actual_vs_pred.png')

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
plt.figure(figsize=(10, 5))
sns.barplot(x=importances[indices], y=X_test.columns[indices], orient='h')
plt.title('Feature Importance (Random Forest)')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('graph_feature_importance.png')


metrics_table = pd.DataFrame({
    'Metric': ['MAE', 'RMSE', 'R2'],
    'Value': [mae, rmse, r2]
})
metrics_table.to_csv('table_metrics.csv', index=False)

model_output = {
    'model': rf,
    'features': list(pd.concat([X_train, X_val]).columns)
}
with open('crop_price_model_rf_v12.pkl', 'wb') as f:
    pickle.dump(model_output, f)

print("--- Model V12 saved successfully as 'crop_price_model_rf_v12.pkl' ---")
print(f"Expected features: {list(pd.concat([X_train, X_val]).columns)}")
