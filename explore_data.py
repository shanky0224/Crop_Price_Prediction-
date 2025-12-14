import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration ---
plt.style.use('seaborn-v0_8-whitegrid')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)


# --- Load Datasets ---
try:
    # Skip the first junk row to read the headers correctly
    price_df = pd.read_csv('bhopal_onion_prices.csv', skiprows=1)

    # The weather file only contains temperature, so we load only those columns.
    weather_cols_to_use = ['time', 'temperature_2m (°C)']
    
    # We will skip the first 3 rows of metadata in the weather file
    weather_df = pd.read_csv('bhopal_weather.csv', skiprows=3, usecols=weather_cols_to_use)
    
    print("--- Datasets loaded successfully! ---")
except FileNotFoundError as e:
    print(f"Error: {e}. Make sure the CSV files are in the same directory.")
    exit()
except Exception as e:
    print(f"A parsing error occurred: {e}")
    print("Please ensure your CSV files have the correct column names and are not corrupted.")
    exit()


# --- Data Cleaning & Preprocessing ---
# BEST PRACTICE: Strip whitespace from column names to prevent KeyErrors
price_df.columns = price_df.columns.str.strip()
weather_df.columns = weather_df.columns.str.strip()

# --- Initial Inspection ---
print(f"--- Price Data Head ---\n{price_df.head()}\n")
print(f"--- Hourly Weather Data Head ---\n{weather_df.head()}\n")


# --- Data Cleaning & Merging ---
# Convert date columns to datetime objects
try:
    # Use the correct column 'Price Date' and date format from the CSV
    price_df['date'] = pd.to_datetime(price_df['Price Date'], format='%d-%b-%y', errors='coerce')
    
    # Use the ISO8601 format to handle inconsistencies
    weather_df['time'] = pd.to_datetime(weather_df['time'], format='ISO8601', errors='coerce')

    # FINAL FIX: Force the temperature column to be a numeric type.
    # 'errors=coerce' will turn any non-numeric text into NaN (missing value)
    weather_df['temperature_2m (°C)'] = pd.to_numeric(weather_df['temperature_2m (°C)'], errors='coerce')

except KeyError as e:
    print(f"KeyError: {e}. One of the expected columns is missing in the CSV files.")
    print("Please check the column names in your CSV files.")
    exit()
except Exception as e:
    print(f"An error occurred during data conversion: {e}")
    exit()

# --- RESAMPLE HOURLY WEATHER DATA TO DAILY ---
print("--- Resampling hourly weather data to daily summaries ---")
weather_df.set_index('time', inplace=True)
# We only aggregate temperature now
daily_weather_df = weather_df.resample('D').agg({
    'temperature_2m (°C)': ['min', 'max']
})
# Flatten the multi-level column index
daily_weather_df.columns = ['temp_min', 'temp_max']
daily_weather_df.reset_index(inplace=True)
daily_weather_df.rename(columns={'time': 'date'}, inplace=True)

print("--- Daily Weather Data Head ---")
print(daily_weather_df.head())


# Drop original date columns and any rows where date conversion failed
price_df = price_df.drop(columns=['Price Date']).dropna(subset=['date'])

# Rename columns for consistency
# Use the correct column 'Modal Price (Rs./Quintal)' and rename it to 'price'
price_df.rename(columns={'Modal Price (Rs./Quintal)': 'price'}, inplace=True)

# We are interested in the 'price' as it's the most frequent price.
price_df = price_df[['date', 'price']].copy()
price_df = price_df[price_df['price'] > 0] # Remove entries with 0 price
price_df.dropna(inplace=True)

# Merge the two datasets on the 'date' column
df = pd.merge(price_df, daily_weather_df, on='date', how='inner')
df.sort_values('date', inplace=True)
df.set_index('date', inplace=True)


print("\n--- Merged & Cleaned Data ---")
print(df.head())
print("\n--- Final Data Info ---")
df.info()

# --- Exploratory Data Analysis (EDA) ---
print("\n--- Performing EDA ---")

# 1. Plot the Price over time
plt.figure(figsize=(15, 7))
plt.plot(df.index, df['price'], label='Modal Price (₹ per Quintal)')
plt.title('Onion Price in Bhopal')
plt.xlabel('Year')
plt.ylabel('Price (₹ per Quintal)')
plt.legend()
plt.savefig('price_trend.png')
print("Saved price trend plot to 'price_trend.png'")

# 2. Plot Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Features')
plt.savefig('correlation_heatmap.png')
print("Saved correlation heatmap to 'correlation_heatmap.png'")

print("\n\n--- EDA Complete. Check the generated PNG files. ---")

