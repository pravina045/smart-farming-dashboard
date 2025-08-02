import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime, timedelta, timezone

# --- 1. Model and Data Management ---
MODEL_FILE = 'crop_model_v5.pkl'

CROP_DATA = {
    'N': [20, 100, 90, 85, 60, 75, 70, 20, 30, 10, 50, 40, 80, 75, 100, 110, 20, 25, 50, 60, 20, 15, 100, 85, 40, 35, 20, 25, 100, 105, 95, 22, 25, 95],
    'P': [130, 85, 42, 58, 55, 62, 45, 18, 25, 15, 55, 30, 25, 30, 15, 20, 15, 20, 55, 65, 30, 35, 20, 18, 35, 40, 60, 55, 85, 80, 82, 125, 25, 15],
    'K': [200, 50, 43, 48, 45, 42, 50, 20, 22, 18, 50, 35, 35, 32, 30, 35, 28, 30, 50, 45, 30, 30, 50, 45, 20, 18, 200, 195, 50, 52, 48, 202, 30, 10],
    'temperature': [22.5, 27, 23.5, 21.7, 23.0, 26.4, 25.1, 22.2, 28.5, 22.1, 26.3, 27.5, 24.5, 25.8, 26.5, 27.2, 33.5, 34.1, 30.5, 32.8, 23.9, 22.8, 30.1, 32.4, 28.8, 27.6, 23.1, 24.5, 23.5, 24.1, 22.9, 23.4, 29, 25],
    'humidity': [92, 80, 82.0, 80.3, 82.3, 80.1, 84.2, 81.6, 70.3, 78.2, 74.5, 71.4, 90.5, 88.3, 95.8, 92.4, 94.8, 95.2, 92.1, 90.3, 92.5, 93.3, 65.2, 68.4, 91.5, 90.2, 84.5, 82.1, 80.5, 82.3, 83.1, 80.2, 55, 93],
    'ph': [6.0, 6.0, 6.5, 7.0, 7.5, 6.8, 6.9, 5.5, 6.2, 5.8, 6.7, 6.9, 6.8, 6.2, 5.8, 6.4, 6.8, 6.5, 6.4, 6.8, 6.0, 6.2, 6.3, 6.1, 5.7, 6.6, 6.8, 6.9, 6.1, 5.9, 6.4, 6.7, 5.5, 6.8],
    'rainfall': [1125, 102, 225, 226.7, 263.9, 242.8, 235.1, 230.4, 150.9, 210.5, 185.2, 170.8, 1700, 1825.3, 1750.8, 1800.2, 105.9, 95.8, 100.2, 110.5, 105.5, 95.8, 110.2, 100.9, 45.5, 50.2, 65.2, 60.9, 70.4, 48.9, 1000, 50, 1000, 950.0],
    'label': ['apple', 'banana', 'rice', 'rice', 'rice', 'rice', 'rice', 'maize', 'maize', 'maize', 'chickpea', 'chickpea', 'jute', 'jute', 'coffee', 'coffee', 'coconut', 'coconut', 'papaya', 'papaya', 'orange', 'orange', 'apple', 'apple', 'banana', 'banana', 'grapes', 'grapes', 'watermelon', 'watermelon', 'muskmelon', 'kidneybeans', 'mango', 'mango']
}
TRAINING_DF = pd.DataFrame(CROP_DATA)

CROP_WATER_REQUIREMENTS = {
    'apple': 1100, 'banana': 1800, 'rice': 1300, 'maize': 600, 'chickpea': 450,
    'jute': 1700, 'coffee': 1500, 'coconut': 2000, 'papaya': 1000, 'orange': 900,
    'grapes': 500, 'watermelon': 500, 'muskmelon': 400, 'kidneybeans': 450, 'mango': 1000
}

IDEAL_NPK = {
    'apple': {'N': 30, 'P': 130, 'K': 200}, 'banana': {'N': 100, 'P': 85, 'K': 50},
    'chickpea': {'N': 50, 'P': 70, 'K': 80}, 'coconut': {'N': 30, 'P': 15, 'K': 30},
    'coffee': {'N': 110, 'P': 35, 'K': 30}, 'grapes': {'N': 30, 'P': 135, 'K': 200},
    'jute': {'N': 80, 'P': 45, 'K': 40}, 'kidneybeans': {'N': 30, 'P': 65, 'K': 20},
    'maize': {'N': 80, 'P': 50, 'K': 50}, 'mango': {'N': 30, 'P': 30, 'K': 30},
    'muskmelon': {'N': 100, 'P': 50, 'K': 50}, 'orange': {'N': 20, 'P': 15, 'K': 10},
    'papaya': {'N': 50, 'P': 55, 'K': 50}, 'rice': {'N': 80, 'P': 45, 'K': 40},
    'watermelon': {'N': 100, 'P': 15, 'K': 50}
}


def train_and_save_model():
    X = TRAINING_DF.drop('label', axis=1)
    y = TRAINING_DF['label']
    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X, y)
    joblib.dump(model, MODEL_FILE)

if not os.path.exists(MODEL_FILE):
    train_and_save_model()

model = joblib.load(MODEL_FILE)

# --- Initialize Session State ---
if 'accounts_df' not in st.session_state:
    st.session_state.accounts_df = pd.DataFrame(columns=["Date", "Description", "Type", "Amount"])
if 'daily_water_need' not in st.session_state:
    st.session_state.daily_water_need = 0.0

# --- Dashboard UI ---
st.set_page_config(page_title="Intelligent Farming System", layout="wide")

ist = timezone(timedelta(hours=5, minutes=30))
st.title("Intelligent Farming System 🧑‍🌾")
current_time = datetime.now(ist).strftime("%A, %B %d, %Y | %I:%M %p %Z")
st.subheader(f"📍 Location: Pune, Maharashtra | 🕒 {current_time}")
st.write("---")

# --- Create Tabs with Icons ---
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🌦️ Weather", "🌾 Crop Recommendation", "🌱 Fertilizer Guide", "💧 Water Management", "💰 Farm Accounts Ledger"])

with tab1:
    st.header("🌦️ Weather Information")
    st.write("Simulated real-time weather and forecast for the Pune region.")

    # --- NEW: Current Weather Section ---
    st.subheader("Current Conditions")
    cw_col1, cw_col2, cw_col3 = st.columns(3)
    current_temp = np.random.randint(25, 29)
    current_humidity = np.random.randint(60, 75)
    current_wind = np.random.randint(8, 15)
    cw_col1.metric("Temperature", f"{current_temp}°C")
    cw_col2.metric("Humidity", f"{current_humidity}%")
    cw_col3.metric("Wind Speed", f"{current_wind} km/h")
    
    st.write("---")

    # --- NEW: Enhanced 5-Day Forecast ---
    st.subheader("5-Day Forecast")
    forecast_cols = st.columns(5)
    weather_icons = {"Sunny": "☀️", "Cloudy": "☁️", "Rainy": "🌧️", "Partly Cloudy": "⛅"}
    wind_directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    
    for i in range(5):
        with forecast_cols[i]:
            with st.container(border=True):
                day = (datetime.now(ist) + timedelta(days=i))
                day_name = day.strftime("%A")
                condition = np.random.choice(list(weather_icons.keys()))
                temp_high = np.random.randint(28, 35)
                temp_low = np.random.randint(20, 24)
                wind_speed = np.random.randint(5, 20)
                wind_dir = np.random.choice(wind_directions)
                precip_chance = np.random.randint(0, 100)

                st.markdown(f"**{day_name}**")
                st.markdown(f"### {weather_icons[condition]} {temp_high}°/{temp_low}°")
                st.write(f"{condition}")
                st.write(f"💧 Rain: {precip_chance}%")
                st.write(f"💨 Wind: {wind_speed} km/h {wind_dir}")


with tab2:
    st.header("🌾 Crop Recommendation Engine")
    st.write("Set your farm's current climate conditions to get a crop recommendation.")
    
    rec_col1, rec_col2, rec_col3 = st.columns(3)
    with rec_col1:
        st.slider("Nitrogen (N)", 0, 150, 85, key='n_val_rec')
        st.slider("Phosphorus (P)", 5, 150, 45, key='p_val_rec')
        st.slider("Potassium (K)", 5, 210, 45, key='k_val_rec')
    with rec_col2:
        st.slider("Temperature (°C)", 9.0, 45.0, 24.0, key="temp_val_rec")
        st.slider("Relative Humidity (%)", 20.0, 100.0, 82.0, key="humidity_val_rec")
    with rec_col3:
        st.slider("Soil pH", 3.0, 10.0, 6.5, key='ph_val_rec')
        st.slider("Rainfall (mm)", 20.0, 2500.0, 220.0, key='rainfall_val_rec')

    if st.button("Recommend Crop"):
        input_data = [[st.session_state.n_val_rec, st.session_state.p_val_rec, st.session_state.k_val_rec, st.session_state.temp_val_rec, st.session_state.humidity_val_rec, st.session_state.ph_val_rec, st.session_state.rainfall_val_rec]]
        prediction = model.predict(input_data)
        st.success(f"✅ Recommended Crop: **{prediction[0].title()}**")

with tab3:
    st.header("🌱 Fertilizer Recommendation Guide")
    st.write("Enter your soil's current nutrient levels and select a crop to get fertilizer advice.")
    
    fert_col1, fert_col2, fert_col3 = st.columns(3)
    with fert_col1:
        st.slider("Current Nitrogen (N) in soil", 0, 150, 50, key='n_val_fert')
    with fert_col2:
        st.slider("Current Phosphorus (P) in soil", 5, 150, 50, key='p_val_fert')
    with fert_col3:
        st.slider("Current Potassium (K) in soil", 5, 210, 50, key='k_val_fert')

    crop_list = sorted(IDEAL_NPK.keys())
    selected_crop_fert = st.selectbox("Select a Crop for Fertilizer Advice", crop_list)

    if st.button("Calculate Fertilizer Needs"):
        ideal = IDEAL_NPK.get(selected_crop_fert, {})
        n_diff = ideal.get('N', 0) - st.session_state.n_val_fert
        p_diff = ideal.get('P', 0) - st.session_state.p_val_fert
        k_diff = ideal.get('K', 0) - st.session_state.k_val_fert

        st.subheader(f"Fertilizer Advice for {selected_crop_fert.title()}")
        res_col1, res_col2, res_col3 = st.columns(3)
        with res_col1:
            if n_diff > 10:
                st.metric(label="Nitrogen (N) Status", value=f"{n_diff:.0f} kg/ha deficit", delta="Needs More", delta_color="inverse")
            else:
                st.metric(label="Nitrogen (N) Status", value="Sufficient", delta="OK", delta_color="normal")
        with res_col2:
            if p_diff > 10:
                st.metric(label="Phosphorus (P) Status", value=f"{p_diff:.0f} kg/ha deficit", delta="Needs More", delta_color="inverse")
            else:
                st.metric(label="Phosphorus (P) Status", value="Sufficient", delta="OK", delta_color="normal")
        with res_col3:
            if k_diff > 10:
                st.metric(label="Potassium (K) Status", value=f"{k_diff:.0f} kg/ha deficit", delta="Needs More", delta_color="inverse")
            else:
                st.metric(label="Potassium (K) Status", value="Sufficient", delta="OK", delta_color="normal")

with tab4:
    st.header("💧 Water Requirement Calculator")
    st.write("Enter your farm details to calculate the estimated daily water needed for your crop.")
    
    calc_col1, calc_col2 = st.columns(2)
    with calc_col1:
        land_area = st.number_input("Land Area (in acres)", min_value=0.1, max_value=1000.0, value=1.0, step=0.1)
    with calc_col2:
        crop_list_water = sorted(CROP_WATER_REQUIREMENTS.keys())
        selected_crop_water = st.selectbox("Select Your Crop", crop_list_water)

    if st.button("Calculate Water Requirement"):
        water_mm_per_season = CROP_WATER_REQUIREMENTS.get(selected_crop_water.lower(), 800)
        total_liters_season = water_mm_per_season * land_area * 102.79
        st.session_state.daily_water_need = total_liters_season / 120
        
    if st.session_state.daily_water_need > 0:
        st.success(f"Estimated daily water requirement for **{selected_crop_water.title()}** on **{land_area} acres** is approximately **{st.session_state.daily_water_need:,.0f} liters**.")

with tab5:
    st.header("💰 Farm Accounts Ledger")

    with st.form("new_transaction_form", clear_on_submit=True):
        st.subheader("Add New Transaction")
        form_cols = st.columns(3)
        desc = form_cols[0].text_input("Description", placeholder="e.g., Sold Wheat")
        trans_type = form_cols[1].selectbox("Type", ["Income", "Expense"])
        amount = form_cols[2].number_input("Amount (₹)", min_value=0.0, format="%.2f")
        
        submitted = st.form_submit_button("Add Transaction")
        if submitted:
            if desc and amount > 0:
                new_entry = pd.DataFrame([{"Date": datetime.now(ist).strftime("%Y-%m-%d"), "Description": desc, "Type": trans_type, "Amount": amount}])
                st.session_state.accounts_df = pd.concat([st.session_state.accounts_df, new_entry], ignore_index=True)
                st.success("Transaction added!")
            else:
                st.error("Please fill in all fields.")

    st.write("---")

    st.subheader("Financial Summary")
    if not st.session_state.accounts_df.empty:
        total_income = st.session_state.accounts_df[st.session_state.accounts_df['Type'] == 'Income']['Amount'].sum()
        total_expense = st.session_state.accounts_df[st.session_state.accounts_df['Type'] == 'Expense']['Amount'].sum()
        net_profit = total_income - total_expense
        
        summary_cols = st.columns(3)
        summary_cols[0].metric("Total Income", f"₹{total_income:,.2f}")
        summary_cols[1].metric("Total Expenses", f"₹{total_expense:,.2f}")
        # Color coding for profit/loss
        if net_profit >= 0:
            summary_cols[2].metric("Net Profit", f"₹{net_profit:,.2f}", delta="Profit", delta_color="normal")
        else:
            summary_cols[2].metric("Net Loss", f"₹{net_profit:,.2f}", delta="Loss", delta_color="inverse")

        st.subheader("All Transactions")
        st.dataframe(st.session_state.accounts_df, use_container_width=True)

        csv = st.session_state.accounts_df.to_csv(index=False).encode('utf-8')
        st.download_button(label="📄 Download Ledger as CSV", data=csv, file_name='farm_accounts_ledger.csv', mime='text/csv')
    else:
        st.info("No transactions recorded yet.")

# --- Footer ---
st.markdown("---")
st.info("Intelligent Farming System © 2025 | A smart solution for modern agriculture.")
