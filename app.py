import streamlit as st
import pandas as pd
import numpy as np
import pickle
import requests
from datetime import date, timedelta
from dateutil.relativedelta import relativedelta
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor


st.set_page_config(
    page_title="Crop Price Prediction",
    page_icon="🧅",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
h1 { color: #4CAF50; text-align: center; font-weight: bold; }
.stButton>button { color: #FFFFFF; background-color: #4CAF50; border-radius: 12px; padding: 10px 24px; border: 2px solid #4CAF50; font-size: 16px; font-weight: bold; width: 100%; transition: all 0.2s ease-in-out; }
.stButton>button:hover { background-color: transparent; color: #4CAF50; border: 2px solid #4CAF50; }
/* General Metric Styling - Thicker border for visual separation */
div[data-testid="stMetric"] { 
    background-color: #1a1a1a; 
    border: 2px solid #4CAF50; /* Slightly thicker border */
    border-radius: 12px; 
    padding: 10px; 
    box-shadow: 0 6px 12px 0 rgba(0,0,0,0.5); /* Deeper shadow */
    color: white; 
    transition: all 0.3s;
}
div[data-testid="stMetricLabel"] { color: #A0A0A0; font-size: 14px; }

/* Custom styling for feature importance bars */
.feature-bar-container {
    padding: 10px;
    border: 1px solid #333;
    border-radius: 8px;
    margin-top: 15px;
    background-color: #1c1c1c;
}
.feature-bar {
    background-color: #4CAF50;
    height: 15px;
    border-radius: 4px;
    margin-bottom: 5px;
    display: flex;
    align-items: center;
}
.feature-label {
    color: #fff;
    font-size: 12px;
    padding-left: 5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
/* Style for prediction output box */
.prediction-box {
    background-color: #262626;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)


# --- 1. Load the Trained Model and Data ---
MODEL_FILE = 'crop_price_model_rf_v12.pkl'

@st.cache_resource
def load_model():
    """Loads the model and the feature list."""
    try:
        with open(MODEL_FILE, 'rb') as f:
            model_data = pickle.load(f)
        return model_data['model'], model_data['features']
    except Exception as e:
        st.error(f"Error loading model {MODEL_FILE}: {e}")
        st.stop()

@st.cache_data
def load_data():
    """Loads and processes all necessary historical data, including arrivals."""
    try:
        # 1. Load Price Data
        price_df = pd.read_csv('bhopal_onion_prices.csv', skiprows=1)
        price_df.columns = price_df.columns.str.strip()
        price_df['date'] = pd.to_datetime(price_df['Price Date'], format='%d-%b-%y', errors='coerce')
        price_df.rename(columns={'Modal Price (Rs./Quintal)': 'price'}, inplace=True)
        price_df = price_df[['date', 'price']].dropna().sort_values('date').set_index('date')
        
        # 2. Load Weather Data (for historical averages)
        weather_cols_to_use = ['time', 'temperature_2m (°C)']
        weather_df = pd.read_csv('bhopal_weather.csv', skiprows=3, usecols=weather_cols_to_use)
        weather_df['time'] = pd.to_datetime(weather_df['time'], format='ISO8601', errors='coerce')
        weather_df['temperature_2m (°C)'] = pd.to_numeric(weather_df['temperature_2m (°C)'], errors='coerce')
        weather_df.set_index('time', inplace=True)
        daily_weather_df = weather_df.resample('D').agg({
            'temperature_2m (°C)': ['min', 'max']
        })
        daily_weather_df.columns = ['temp_min', 'temp_max']
        daily_weather_df.index.name = 'date'
        
        # 3. Load Arrivals Data (for historical averages)
        arrivals_df = pd.read_csv('bhopal_onion_arrivals.csv', skiprows=1) 
        arrivals_df.columns = arrivals_df.columns.str.strip()
        arrivals_df.columns = [col.replace(' (Rs./Quintal)', '').replace(' ', '_') for col in arrivals_df.columns]
        arrivals_df['date'] = pd.to_datetime(arrivals_df['Reported_Date'], format='%d-%b-%y', errors='coerce') 
        arrivals_df.rename(columns={'Arrivals_(Tonnes)': 'quantity'}, inplace=True)
        arrivals_df['quantity'] = arrivals_df['quantity'] * 10 # Convert to Quintals
        arrivals_df = arrivals_df[['date', 'quantity']].dropna(subset=['date', 'quantity']).set_index('date')
        
        # Combine everything for trend lookups
        combined_df = price_df.merge(daily_weather_df, on='date', how='inner')
        combined_df = combined_df.merge(arrivals_df, on='date', how='left')
        combined_df['quantity'].fillna(0, inplace=True)
        
        return combined_df.sort_index(ascending=True)
    except FileNotFoundError:
        st.error("One or more required data files ('bhopal_onion_prices.csv', 'bhopal_weather.csv', 'bhopal_onion_arrivals.csv') were not found. Please ensure they are present.")
        return pd.DataFrame()

model, feature_list = load_model()
combined_data = load_data()


# --- 2. Feature Generation Functions for Prediction ---
def get_historical_test_data(data):
    """Re-runs feature engineering on the historical data to get the test set."""
    # Apply V12 feature engineering logic
    df = data.copy()
    
    df['month'] = df.index.month
    df['year'] = df.index.year
    df['day_of_week'] = df.index.dayofweek

    df['price_lag_1'] = df['price'].shift(1) 
    df['price_ma_30'] = df['price'].rolling(window=30).mean().shift(1) 
    df['price_volatility'] = df['price'].rolling(window=30).std().shift(1) 
    
    df['arrival_lag_1'] = df['quantity'].shift(1)
    df['arrival_ma_7'] = df['quantity'].rolling(window=7).mean().shift(1)

    # CRITICAL: Price to Arrival Ratio now uses the fast price signal (price_lag_1)
    df['price_arrival_ratio'] = df['price_lag_1'] / (df['arrival_ma_7'] + 1)
    
    df.dropna(inplace=True)
    df.drop(columns=['quantity'], inplace=True)
    
    # Use the 85% mark from the training script to isolate the test set
    val_end = int(len(df) * 0.85)
    test_df = df.iloc[val_end:]
    
    return test_df.drop('price', axis=1), test_df['price']

def get_last_known_features(data, window_days):
    """
    Calculates required lagged and rolling features from the end of the combined historical data.
    """
    if data.empty:
        # Fallback values if no historical data is available
        return {
            'price_lag_1': 1500.0, 
            'price_ma_30': 1500.0, 
            'price_volatility': 200.0,
            'arrival_lag_1': 500.0,
            'arrival_ma_7': 500.0
        }

    last_date = data.index[-1]
    
    price_lag_1 = data['price'].iloc[-1]
    arrival_lag_1 = data['quantity'].iloc[-1]
    
    lookback_window = data.loc[last_date - timedelta(days=window_days):last_date]
    price_ma_30 = lookback_window['price'].mean()
    price_volatility = lookback_window['price'].std()
    arrival_ma_7 = data['quantity'].iloc[-7:].mean() 
    
    return {
        'price_lag_1': price_lag_1, 
        'price_ma_30': price_ma_30, 
        'price_volatility': price_volatility,
        'arrival_lag_1': arrival_lag_1,
        'arrival_ma_7': arrival_ma_7
    }


def get_weather_forecast(target_date):
    """Fetches weather forecast or uses historical average."""
    today = date.today()
    date_str = target_date.strftime('%Y-%m-%d')
    latitude, longitude = 23.25, 77.41
    temp_min, temp_max = None, None

    # Check if date is within 14-day forecast window
    if (target_date - today).days <= 14 and target_date > today:
        try:
            # Short-Term Forecast (Live API call)
            url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&daily=temperature_2m_max,temperature_2m_min&timezone=auto&start_date={date_str}&end_date={date_str}"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            temp_min = data['daily']['temperature_2m_min'][0]
            temp_max = data['daily']['temperature_2m_max'][0]
            return temp_min, temp_max, "Short-Term Forecast (Live Data)"
        except Exception:
            pass
            
    # Long-Term Estimate (Historical Average)
    if not combined_data.empty:
        day_of_year = target_date.timetuple().tm_yday
        temp_data = combined_data.loc[combined_data.index.dayofyear == day_of_year]
        if not temp_data.empty:
            temp_min = temp_data['temp_min'].mean()
            temp_max = temp_data['temp_max'].mean()
            return temp_min, temp_max, "Long-Term Estimate (Historical Avg.)"

    return None, None, "Data Missing"



@st.cache_data
def calculate_metrics(_model, combined_data):
    X_test, y_test = get_historical_test_data(combined_data)
    y_pred = _model.predict(X_test)
    model_r2 = r2_score(y_test, y_pred)
    model_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    y_naive = X_test['price_lag_1']
    naive_r2 = r2_score(y_test, y_naive)
    naive_rmse = np.sqrt(mean_squared_error(y_test, y_naive))
    # Feature importance for Random Forest only:
    importance_df = pd.Series(_model.feature_importances_, index=feature_list).sort_values(ascending=False)
    return model_r2, model_rmse, naive_r2, naive_rmse, importance_df

model_r2, model_rmse, naive_r2, naive_rmse, feature_importance = calculate_metrics(model, combined_data)


# --- 5. Streamlit User Interface ---
st.title('Crop Price Prediction')
st.markdown("Forecasting using **Random Forest** with integrated **Market Arrivals (Quantity)** data.")

# --- Historical Price Chart ---
st.subheader("Historical Price Trend (Last 365 Days)")
if not combined_data.empty:
    chart_data = combined_data['price'].last('365D')
    st.line_chart(chart_data)

st.markdown("---")

# --- Prediction Section ---
st.subheader("Get a Future Price Prediction")
col1, col_center = st.columns([1, 2]) # Reduced columns for cleaner layout

with col1:
    today = date.today()
    selected_date = st.date_input(
        'Select a prediction date:',
        value=today + timedelta(days=7),
        min_value=today + timedelta(days=1),
        max_value=today + relativedelta(years=1)
    )
    predict_button = st.button('Predict Price')

# --- Prediction Logic and Display ---
if predict_button:
    if selected_date:
        
        temp_min, temp_max, prediction_type = get_weather_forecast(selected_date)
        trend_features = get_last_known_features(combined_data, 30)
        last_price = trend_features['price_lag_1'] # Get the last known price for comparison
        
        if temp_min is not None and temp_max is not None:
            # Calculate the final feature required for prediction
            price_arrival_ratio = trend_features['price_lag_1'] / (trend_features['arrival_ma_7'] + 1)
            
            features = pd.DataFrame({
                'temp_min': [temp_min], 'temp_max': [temp_max],
                'month': [selected_date.month], 'year': [selected_date.year],
                'day_of_week': [selected_date.weekday()], 
                
                # Price Lag/Trend Features
                'price_lag_1': [trend_features['price_lag_1']], 
                'price_ma_30': [trend_features['price_ma_30']], 
                'price_volatility': [trend_features['price_volatility']],
                
                # Arrival Features
                'arrival_lag_1': [trend_features['arrival_lag_1']],
                'arrival_ma_7': [trend_features['arrival_ma_7']],
                
                # Causal Feature
                'price_arrival_ratio': [price_arrival_ratio]
            })
            
            features = features[feature_list]
            prediction = model.predict(features)[0]
            
            # Determine prediction change and color
            delta = prediction - last_price
            delta_str = f"₹ {delta:.2f}"
            delta_color = "inverse" if delta < 0 else "normal"
            
            with col_center:
                st.markdown(f'<div class="prediction-box">', unsafe_allow_html=True)
                st.write(f"### Forecast for {selected_date.strftime('%d %B, %Y')}")
                st.markdown(f'<p style="color: #A0A0A0; margin-top: -15px;">{prediction_type}</p>', unsafe_allow_html=True)

                # Big Price Metric in the center
                st.metric(
                    label="Predicted Modal Price (₹/Quintal)", 
                    value=f"₹ {prediction:.0f}",
                    delta=delta_str,
                    delta_color=delta_color
                )
                
                st.markdown("#### Key Causal Inputs")
                col_inputs_a, col_inputs_b = st.columns(2)
                
                col_inputs_a.metric(
                    label="Last Known Price (₹)", 
                    value=f"₹ {last_price:.0f}",
                )
                col_inputs_b.metric(
                    label="7-Day Avg. Supply (Quintals)", 
                    value=f"{trend_features['arrival_ma_7']:.0f}"
                )
                
                # New line for Causal Indicators
                st.markdown(f"<p style='margin-top: 10px; font-weight: bold;'>Inferred Market Pressure:</p>", unsafe_allow_html=True)
                
                col_inputs_c, col_inputs_d = st.columns(2)
                
                col_inputs_c.metric(
                    label="Price/Arrival Ratio",
                    value=f"{price_arrival_ratio:.2f}",
                    help="A higher ratio means lower supply relative to price, anticipating pressure."
                )
                col_inputs_d.metric(
                    label="30-Day Volatility (Std. Dev.)",
                    value=f"₹ {trend_features['price_volatility']:.0f}",
                    help="Measure of price instability in the last month. Higher value predicts higher risk."
                )

                st.markdown('</div>', unsafe_allow_html=True)
        else:
            with col1:
                st.error("Could not retrieve the necessary weather data. Prediction aborted.")

# --- Sidebar: Metrics and Feature Importance ---
st.sidebar.header("Model Evaluation (Test Set)")
# NOTE: X_test is defined within calculate_metrics via get_historical_test_data. We need to call that function to access X_test indices.
try:
    X_test, _ = get_historical_test_data(combined_data)
    st.sidebar.markdown(f"**Testing Period:** {X_test.index.min().date()} to {X_test.index.max().date()}")
except:
    st.sidebar.markdown(f"**Testing Period:** N/A (Data not fully loaded)")


st.sidebar.subheader("Performance Comparison")
col_s1, col_s2 = st.sidebar.columns(2)

# Display Custom Model Metrics with color-coding based on beating Naive RMSE
model_beats_naive = model_rmse < naive_rmse
col_s1.metric(
    label="Your Model RMSE", 
    value=f"₹ {model_rmse:.2f}",
    delta=f"Better by ₹ {abs(model_rmse - naive_rmse):.2f}",
    delta_color="normal" if model_beats_naive else "inverse",
    help="Your RMSE must be lower than the Naïve Model's RMSE to show predictive value."
)
col_s1.metric(
    label="Your Model R² Score", 
    value=f"{model_r2:.2f}",
    delta_color="normal" if model_r2 > 0 else "inverse",
    help="A score > 0 means the model is better than predicting the mean price."
)


# Display Naïve Model Metrics (Baseline)
col_s2.metric(
    label="Naïve Model RMSE", 
    value=f"₹ {naive_rmse:.2f}",
    help="The baseline error if we simply predict yesterday's price."
)
col_s2.metric(
    label="Naïve Model R² Score", 
    value=f"{naive_r2:.2f}",
)

st.sidebar.markdown("---")

st.sidebar.subheader("Feature Importance (Top 5)")
st.sidebar.markdown("Shows which features the XGBoost model relies on the most. The higher the score, the more that feature is used for splitting decisions.")

# Display Feature Importance
max_importance = feature_importance.max()
top_n = 5

st.sidebar.markdown('<div class="feature-bar-container">', unsafe_allow_html=True)
for feature, score in feature_importance.head(top_n).items():
    width_percent = (score / max_importance) * 100
    # Clean up feature names for display
    display_name = feature.replace('_', ' ').title().replace('Ma', 'MA')
    st.sidebar.markdown(f"""
    <div style="margin-bottom: 10px;">
        <div style="color: white; font-size: 14px; margin-bottom: 3px;">{display_name}</div>
        <div class="feature-bar" style="width: {width_percent:.2f}%;">
            <span class="feature-label">{score:.0f}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
st.sidebar.markdown('</div>', unsafe_allow_html=True)
