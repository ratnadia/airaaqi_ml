import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from utils import get_aqi_category

# Load model
with open(Path("model") / "xgb_model.pkl", "rb") as f:
    bundle = pickle.load(f)

model    = bundle["model"]
features = bundle["features"]
le       = bundle["label_encoder"]

# Load data
df = pd.read_csv(Path("data") / "city_day_clean.csv", parse_dates=["Date"])
df["City_enc"] = le.transform(df["City"])

# AQI category colors
aqi_colors = {
    "Good": "#16A34A",
    "Satisfactory": "#84CC16",
    "Moderate": "#EAB308",
    "Poor": "#F97316",
    "Very Poor": "#DC2626",
    "Severe": "#7F1D1D"
}

# Page config
st.set_page_config(page_title="AQI Predictor", layout="wide")

# Dark theme CSS
st.markdown("""
<style>
.main {
    background-color: #020617;
}

h1, h2, h3 {
    color: white;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: #1E293B;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.3);
    border-left: 5px solid #2563EB;
    color: white;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 15px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #1E293B;
    border-radius: 10px;
    padding: 10px 20px;
    color: white;
}

.stTabs [aria-selected="true"] {
    background-color: #2563EB;
    color: white;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
    background-color: #2563EB;
    color: white;
    border: none;
}

.stButton button:hover {
    background-color: #1D4ED8;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0F172A;
}

section[data-testid="stSidebar"] * {
    color: white;
}

/* Plotly chart styling */
.js-plotly-plot {
    border-radius: 16px;
    overflow: hidden;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
# Air Quality Intelligence Dashboard

Predict, analyze, and explore Air Quality Index (AQI)
across major Indian cities using Machine Learning.

---
""")

st.info(
    "Monitor air quality trends, understand pollution drivers, and simulate environmental interventions using machine learning."
)

# Tabs
tab1, tab2, tab3 = st.tabs(["📈 City Insights", "🔍 AQI Drivers", "🧪 Scenario Analysis"])

# Tab 1: City Insights
with tab1:
    city = st.selectbox("Select city", sorted(df["City"].unique()))
    city_data = df[df["City"] == city].sort_values("Date")
    latest = city_data.iloc[-1]

    row = latest.copy()
    row["City_enc"] = le.transform([row["City"]])[0]
    X_row = pd.DataFrame([row[features]])

    pred_aqi = model.predict(X_row)[0]
    category, color, message = get_aqi_category(pred_aqi)
    
    st.markdown(
        f"""
        <div style="
        padding:20px;
        border-radius:15px;
        background:{aqi_colors.get(category,'#2563EB')};
        color:white;
        font-size:20px;
        font-weight:600;
        text-align:center;">
        Predicted AQI: {pred_aqi:.0f}<br>
        {category}
        </div>
        """,
        unsafe_allow_html=True
    )

    gauge_col, metric_col = st.columns([1.2, 1])

    with gauge_col:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=float(pred_aqi),
                title={"text": "Current AQI"},
                gauge={
                    "axis": {"range": [0, 500]},
                    "bar": {"color": "#2563EB"},
                    "steps": [
                        {"range": [0, 50], "color": "#22C55E"},
                        {"range": [50, 100], "color": "#84CC16"},
                        {"range": [100, 200], "color": "#EAB308"},
                        {"range": [200, 300], "color": "#F97316"},
                        {"range": [300, 400], "color": "#DC2626"},
                        {"range": [400, 500], "color": "#7F1D1D"},
                    ],
                },
            )
        )

        fig_gauge.update_layout(
            height=350,
            margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor="#0F172A",
            font=dict(color="white", size=14)
        )

        st.plotly_chart(fig_gauge, use_container_width=True)

    with metric_col:
        st.metric("Predicted AQI", f"{pred_aqi:.0f}")
        st.metric("AQI Category", category)
        st.metric("City", city)
        st.success(message)

    # 90-Day AQI Trend chart with dark theme
    fig = px.line(
        city_data.tail(90),
        x="Date",
        y="AQI",
        title=f"90-Day AQI Trend — {city}"
    )

    fig.update_layout(
        template="plotly_dark",
        height=500,
        title_x=0.02,
        hovermode="x unified",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font=dict(color="white", size=14),
        xaxis=dict(
            showgrid=False,
            color="white"
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.15)",
            color="white"
        ),
        margin=dict(l=20, r=20, t=60, b=20)
    )

    fig.update_traces(
        line=dict(
            width=4,
            color="#60A5FA"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

# Tab 2: AQI Drivers
with tab2:
    st.subheader("🔍 Understanding AQI Drivers")

    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    }).sort_values("Importance")

    fig2 = px.bar(
        feat_df.tail(10),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top AQI Influencing Factors"
    )

    fig2.update_layout(
        template="plotly_dark",
        height=500,
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font=dict(color="white", size=14),
        xaxis=dict(
            showgrid=False,
            color="white"
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.15)",
            color="white"
        ),
        margin=dict(l=20, r=20, t=60, b=20)
    )

    # Fixed: Use 'marker' instead of 'line' for bar charts
    fig2.update_traces(
        marker=dict(
            color="#60A5FA",
            line=dict(width=4, color="#0F172A")
        )
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### PM2.5 Sensitivity Analysis")

    base_row = pd.DataFrame([df[features].median()])
    pm25_range = np.linspace(0, 500, 100)
    pdp_preds = []

    for val_pm in pm25_range:
        r = base_row.copy()
        r["PM2.5"] = val_pm
        pdp_preds.append(model.predict(r)[0])

    fig3 = px.line(
        x=pm25_range,
        y=pdp_preds,
        labels={
            "x": "PM2.5",
            "y": "Predicted AQI"
        },
        title="Impact of PM2.5 Concentration on Predicted AQI"
    )

    fig3.update_layout(
        template="plotly_dark",
        height=500,
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font=dict(color="white", size=14),
        xaxis=dict(
            showgrid=False,
            color="white"
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.15)",
            color="white"
        ),
        margin=dict(l=20, r=20, t=60, b=20)
    )

    fig3.update_traces(
        line=dict(
            width=4,
            color="#60A5FA"
        )
    )

    st.plotly_chart(fig3, use_container_width=True)

# Tab 3: Scenario Analysis
with tab3:
    st.subheader("🧪 Air Quality Scenario Simulator")
    st.caption(
        "Adjust pollutant concentrations and observe their projected impact on AQI."
    )

    city2 = st.selectbox(
        "City",
        sorted(df["City"].unique()),
        key="whatif_city"
    )

    city_data2 = df[df["City"] == city2].sort_values("Date")
    latest2 = city_data2.iloc[-1]

    pm25_delta = st.slider("PM2.5 change (%)", -50, 50, 0)
    pm10_delta = st.slider("PM10 change (%)", -50, 50, 0)
    no2_delta = st.slider("NO2 change (%)", -50, 50, 0)

    base = latest2.copy()
    base["City_enc"] = le.transform([base["City"]])[0]
    X_base = pd.DataFrame([base[features]])
    base_pred = model.predict(X_base)[0]

    modified = latest2.copy()
    modified["PM2.5"] *= (1 + pm25_delta / 100)
    modified["PM10"] *= (1 + pm10_delta / 100)
    modified["NO2"] *= (1 + no2_delta / 100)
    modified["City_enc"] = le.transform([modified["City"]])[0]
    X_mod = pd.DataFrame([modified[features]])
    new_pred = model.predict(X_mod)[0]

    cat_new, color_new, msg_new = get_aqi_category(new_pred)

    col1, col2 = st.columns(2)

    col1.metric(
        "Current AQI",
        f"{base_pred:.0f}"
    )

    col2.metric(
        "Projected AQI",
        f"{new_pred:.0f}",
        delta=f"{new_pred-base_pred:.0f}"
    )

    st.markdown(f"""
    ### Scenario Outcome

    **Predicted Category:** {cat_new}

    **Health Advisory:** {msg_new}
    """)

    st.markdown(
        f"""
        <div style="
            background:{aqi_colors.get(cat_new, '#2563EB')};
            padding:18px;
            border-radius:12px;
            color:white;
            font-weight:600;
            text-align:center;">
            {cat_new} • {msg_new}
        </div>
        """,
        unsafe_allow_html=True
    )

st.caption(
    "Air Quality Intelligence Dashboard • Powered by XGBoost • Built with Streamlit"
)