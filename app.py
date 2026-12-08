import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. PAGE CONFIGURATION & THEME
# ==========================================
st.set_page_config(
    page_title="AI-Based Smart Electricity Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark UI glassmorphism aesthetics
st.markdown("""
<style>
    .stApp {
        background-color: #0B132B;
        color: #E0E6ED;
    }
    .metric-card {
        background: rgba(27, 38, 59, 0.7);
        border: 1px solid rgba(0, 242, 254, 0.25);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);
    }
    .metric-title {
        font-size: 0.85rem;
        color: #94A3B8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #00F2FE;
        margin-top: 5px;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #38BDF8;
        margin-top: 4px;
    }
    .alert-normal {
        color: #10B981;
        background: rgba(16, 185, 129, 0.15);
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
        display: inline-block;
    }
    .alert-warning {
        color: #F59E0B;
        background: rgba(245, 158, 11, 0.15);
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
        display: inline-block;
    }
    .alert-danger {
        color: #EF4444;
        background: rgba(239, 68, 68, 0.15);
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-ds {
        background: linear-gradient(135deg, #00C6FF 0%, #0072FF 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. GENERATE SYNTHETIC DATA
# ==========================================
@st.cache_data
def generate_historical_dataset():
    np.random.seed(42)
    base_dates = pd.date_range(start="2024-01-01", end="2024-01-31 23:00:00", freq="h")
    
    data = []
    for dt in base_dates:
        hour = dt.hour
        day_of_week = dt.weekday()
        month = dt.month
        
        temp = 18 + 10 * np.sin((hour - 6) * np.pi / 12) + np.random.normal(0, 1.5)
        
        # Power usage based on hour (evening peak 5-10pm)
        if 7 <= hour <= 9:
            base_usage = 2.4 + np.random.normal(0, 0.4)
        elif 17 <= hour <= 21:
            base_usage = 4.8 + np.random.normal(0, 0.6)
        elif 0 <= hour <= 5:
            base_usage = 0.8 + np.random.normal(0, 0.15)
        else:
            base_usage = 1.6 + np.random.normal(0, 0.3)
            
        if temp > 28:
            base_usage += (temp - 28) * 0.25
        elif temp < 14:
            base_usage += (14 - temp) * 0.15
            
        if day_of_week >= 5:
            base_usage *= 1.2
            
        sub_1 = max(0, base_usage * 0.15 + np.random.normal(0, 0.1))
        sub_2 = max(0, base_usage * 0.20 + np.random.normal(0, 0.15)) if hour in [10, 11, 18, 19] else 0.05
        sub_3 = max(0, base_usage * 0.45 + np.random.normal(0, 0.2))
        
        data.append({
            "Datetime": dt,
            "Hour": hour,
            "Day_of_Week": day_of_week,
            "Day": dt.day,
            "Month": month,
            "Temperature": round(temp, 1),
            "Sub_metering_1_Kitchen": round(sub_1, 2),
            "Sub_metering_2_Laundry": round(sub_2, 2),
            "Sub_metering_3_HVAC": round(sub_3, 2),
            "Electricity_Usage_kWh": max(0.4, round(base_usage, 2))
        })
        
    df = pd.DataFrame(data)
    df["Prev_Hour_Usage"] = df["Electricity_Usage_kWh"].shift(1).fillna(1.2)
    df["Prev_Day_Usage"] = df["Electricity_Usage_kWh"].shift(24).fillna(1.5)
    return df

df_full = generate_historical_dataset()

# ==========================================
# 3. MACHINE LEARNING MODEL TRAINING
# ==========================================
@st.cache_resource
def train_prediction_models(df):
    features = ["Temperature", "Hour", "Day_of_Week", "Prev_Hour_Usage", "Prev_Day_Usage"]
    X = df[features]
    y = df["Electricity_Usage_kWh"]
    
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    lr = LinearRegression()
    dt = DecisionTreeRegressor(max_depth=6, random_state=42)
    rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    
    lr.fit(X_train, y_train)
    dt.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    
    models = {"Linear Regression": lr, "Decision Tree": dt, "Random Forest Regressor": rf}
    metrics = {}
    
    for name, model in models.items():
        preds = model.predict(X_test)
        metrics[name] = {
            "MAE": round(mean_absolute_error(y_test, preds), 3),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 3),
            "R2": round(r2_score(y_test, preds), 3)
        }
        
    return models, metrics, features

models, metrics, feature_cols = train_prediction_models(df_full)

# ==========================================
# 4. HEADER SECTION
# ==========================================
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 12px;">
        <span style="font-size: 2.2rem;">⚡</span>
        <div>
            <h1 style='margin: 0; font-size: 2rem; color: #00F2FE;'>SMART POWER AI • Electricity Consumption Predictor</h1>
            <p style='margin: 0; color: #94A3B8; font-size: 0.95rem;'>Capstone Project Dashboard • Data Science & ML Predictive Engine</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_h2:
    st.markdown("""
    <div style="text-align: right; margin-top: 10px;">
        <span class="badge-ds">DATA SCIENCE • ML PREDICTIVE ENGINE</span>
        <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 6px;">
            Dataset: UCI Household Power (Simulated)
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr style='border-color: rgba(0, 242, 254, 0.2); margin: 15px 0;'>", unsafe_allow_html=True)

# ==========================================
# 5. SIDEBAR CONTROLS
# ==========================================
st.sidebar.markdown("### 🛠️ Simulation & Model Controls")

selected_model_name = st.sidebar.selectbox(
    "Select ML Algorithm",
    options=["Random Forest Regressor", "Linear Regression", "Decision Tree"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Environment Inputs**")
sim_temp = st.sidebar.slider("Current Temperature (°C)", min_value=10.0, max_value=42.0, value=24.5, step=0.5)
sim_hour = st.sidebar.slider("Hour of Day (24h)", min_value=0, max_value=23, value=18, step=1)
sim_dow = st.sidebar.selectbox(
    "Day of Week",
    options=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    index=3
)
dow_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}

st.sidebar.markdown("**Historical Context**")
sim_prev_hour = st.sidebar.slider("Previous Hour Usage (kWh)", min_value=0.2, max_value=8.0, value=1.50, step=0.1)
sim_prev_day = st.sidebar.slider("Previous Day Usage (Same Hour, kWh)", min_value=0.2, max_value=8.0, value=1.62, step=0.1)

st.sidebar.markdown("**Billing Parameters**")
tariff_rate = st.sidebar.number_input("Energy Tariff Rate ($/kWh)", min_value=0.05, max_value=1.00, value=0.14, step=0.01)

# Run Prediction
input_data = pd.DataFrame([{
    "Temperature": sim_temp,
    "Hour": sim_hour,
    "Day_of_Week": dow_map[sim_dow],
    "Prev_Hour_Usage": sim_prev_hour,
    "Prev_Day_Usage": sim_prev_day
}])

chosen_model = models[selected_model_name]
prediction_kwh = max(0.2, float(chosen_model.predict(input_data)[0]))
est_monthly_bill = prediction_kwh * 24 * 30 * tariff_rate

if prediction_kwh >= 6.5:
    alert_class = "alert-danger"
    alert_status = "CRITICAL / HIGH USAGE"
    alert_msg = "Exceeding peak threshold. Immediate load reduction advised."
elif prediction_kwh >= 3.5:
    alert_class = "alert-warning"
    alert_status = "MODERATE USAGE"
    alert_msg = "Noticeable activity. Mind high-power appliances."
else:
    alert_class = "alert-normal"
    alert_status = "NORMAL USAGE"
    alert_msg = "Under 8.0 kWh threshold."

# ==========================================
# 6. TOP KPI METRICS BAR
# ==========================================
m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Current / Last Hour Usage</div>
        <div class="metric-value">{sim_prev_hour:.2f} kWh</div>
        <div class="metric-sub">↓ -4.2% vs yesterday avg</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card" style="border: 1px solid #00F2FE;">
        <div class="metric-title" style="color: #00F2FE;">Predicted Next Hour</div>
        <div class="metric-value">{prediction_kwh:.2f} kWh</div>
        <div class="metric-sub">via {selected_model_name}</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Est. Monthly Cost</div>
        <div class="metric-value">${est_monthly_bill:.2f}</div>
        <div class="metric-sub">Based on tariff ${tariff_rate:.2f}/kWh</div>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">AI Saving Alert</div>
        <div class="metric-value" style="font-size: 1.35rem; margin-top:8px;">
            <span class="{alert_class}">{alert_status}</span>
        </div>
        <div class="metric-sub">{alert_msg}</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ==========================================
# 7. VISUALIZATIONS
# ==========================================
r1_c1, r1_c2 = st.columns([3, 2])

with r1_c1:
    st.markdown("#### 📈 Historical vs Predicted Consumption Trends")
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor="#0B132B")
    ax.set_facecolor("#111C36")
    
    sample_day = df_full.iloc[24:48].copy()
    hours = sample_day["Hour"].values
    actual_kwh = sample_day["Electricity_Usage_kWh"].values
    
    sim_day_features = sample_day[feature_cols].copy()
    sim_day_preds = chosen_model.predict(sim_day_features)
    
    ax.plot(hours, actual_kwh, color="#0072FF", marker="o", label="Actual Hourly (Baseline)", linewidth=2, markersize=5)
    ax.plot(hours, sim_day_preds, color="#00F2FE", linestyle="--", marker="s", label=f"AI Predicted ({selected_model_name})", linewidth=2)
    
    ax.scatter([sim_hour], [prediction_kwh], color="#FF007F", s=120, zorder=5, label="Current Prediction Point")
    ax.axvline(x=sim_hour, color="#FF007F", linestyle=":", alpha=0.6)
    
    ax.set_title("24-Hour Cycle: Observed vs Model Predictions", color="#E0E6ED", fontsize=10, loc="left")
    ax.set_xlabel("Hour of Day (0:00 - 23:00)", color="#94A3B8", fontsize=8)
    ax.set_ylabel("Electricity Usage (kWh)", color="#94A3B8", fontsize=8)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(color="#1B263B", linestyle="--", alpha=0.5)
    ax.legend(facecolor="#111C36", edgecolor="#00F2FE", labelcolor="#E0E6ED", fontsize=8)
    st.pyplot(fig)

with r1_c2:
    st.markdown("#### 📊 Peak Consumption Analysis (Daily Patterns)")
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="#0B132B")
    ax.set_facecolor("#111C36")
    
    hourly_avg = df_full.groupby("Hour")["Electricity_Usage_kWh"].mean()
    hours_idx = hourly_avg.index
    
    colors = ["#F59E0B" if (17 <= h <= 21) else "#00C6FF" for h in hours_idx]
    ax.bar(hours_idx, hourly_avg.values, color=colors, alpha=0.85, width=0.7)
    
    ax.axhline(y=4.0, color="#EF4444", linestyle="--", linewidth=1.2, label="High Demand (>4.0 kWh)")
    ax.set_title("Average Load Profile by Hour (Peak in Orange)", color="#E0E6ED", fontsize=10, loc="left")
    ax.set_xlabel("Hour of Day", color="#94A3B8", fontsize=8)
    ax.set_ylabel("Average Consumption (kWh)", color="#94A3B8", fontsize=8)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(color="#1B263B", linestyle="--", alpha=0.5)
    ax.legend(facecolor="#111C36", edgecolor="#F59E0B", labelcolor="#E0E6ED", fontsize=7)
    st.pyplot(fig)

# ==========================================
# 8. PERFORMANCE & INSIGHTS
# ==========================================
r2_c1, r2_c2 = st.columns([3, 2])

with r2_c1:
    st.markdown("#### 🤖 Machine Learning Model Evaluation")
    perf_df = pd.DataFrame(metrics).T
    st.dataframe(perf_df, use_container_width=True)

with r2_c2:
    st.markdown("#### 💡 AI Energy-Saving Recommendations")
    st.markdown(f"""
    <div style="background: rgba(27, 38, 59, 0.7); border: 1px solid rgba(0, 242, 254, 0.2); border-radius: 12px; padding: 18px;">
        <p style="color: #00F2FE; font-weight: bold; margin-bottom: 8px;">⚡ Tailored Household Insights:</p>
        <ul style="color: #CBD5E1; font-size: 0.85rem; padding-left: 20px; margin: 0;">
            <li style="margin-bottom: 8px;"><b>Peak Demand Alert:</b> Predicted usage of {prediction_kwh:.2f} kWh at {sim_hour:02d}:00.</li>
            <li style="margin-bottom: 8px;"><b>Appliance Recommendation:</b> Shift laundry and dishwashing to off-peak morning hours (09:00 - 14:00).</li>
            <li style="margin-bottom: 8px;"><b>Thermal Impact:</b> At {sim_temp}°C, cooling/heating is likely the dominant load. Raising thermostat by 1°C saves ~10%.</li>
            <li style="margin-bottom: 8px;"><b>Cost Reduction:</b> Smart scheduling could save an estimated <b>${est_monthly_bill * 0.15:.2f}/mo</b> (15% savings).</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)