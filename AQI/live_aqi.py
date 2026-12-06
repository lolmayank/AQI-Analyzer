
import requests
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Supported cities

CITIES = {
    "Delhi": (28.6139, 77.2090),
    "New Delhi": (28.6139, 77.2090),
    "Faridabad": (28.4089, 77.3178),
    "Noida": (28.5355, 77.3910),
    "Ghaziabad": (28.6692, 77.4538),
    "Gurugram": (28.4595, 77.0266),
    "Mumbai": (19.0760, 72.8777),
    "Kolkata": (22.5726, 88.3639),
    "Chennai": (13.0827, 80.2707),
    "Bengaluru": (12.9716, 77.5946),
    "Lucknow": (26.8467, 80.9462),
    "Jaipur": (26.9124, 75.7873),
    "Patna": (25.5941, 85.1376),
    "Hyderabad": (17.3850, 78.4867),
    "Chandigarh": (30.7333, 76.7794),
    "Ahmedabad": (23.0225, 72.5714),
    "Pune": (18.5204, 73.8567),
    "Amritsar": (31.6340, 74.8723)
}

# Fetch current air quality data

@st.cache_data(ttl=600)
def fetch_live_aqi(city):

    lat, lon = CITIES[city]

    url = (
        "https://air-quality-api.open-meteo.com"
        "/v1/air-quality"
    )

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "us_aqi,pm2_5,pm10,"
            "carbon_monoxide,nitrogen_dioxide,"
            "sulphur_dioxide,ozone"
        ),
        "hourly": "us_aqi,pm2_5,pm10",
        "timezone": "Asia/Kolkata",
        "past_days": 1,
        "forecast_days": 1
    }

    response = requests.get(
        url,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    return response.json()


# US AQI classification

def live_category(aqi):

    if aqi <= 50:
        return (
            "Good", "#22c55e",
            "Air quality is satisfactory."
        )

    elif aqi <= 100:
        return (
            "Moderate", "#eab308",
            "Unusually sensitive people should take care."
        )

    elif aqi <= 150:
        return (
            "Unhealthy for Sensitive Groups",
            "#f97316",
            "Sensitive people should reduce prolonged outdoor exertion."
        )

    elif aqi <= 200:
        return (
            "Unhealthy", "#ef4444",
            "Reduce prolonged outdoor exertion."
        )

    elif aqi <= 300:
        return (
            "Very Unhealthy", "#a855f7",
            "Avoid strenuous outdoor activities."
        )

    else:
        return (
            "Hazardous", "#881337",
            "Avoid outdoor exertion and follow official health advisories."
        )


# Live AQI dashboard

def show_live_aqi():

    st.subheader("🔴 Live Air Quality Monitor")

    st.caption(
        "Current model-based estimates | US AQI Scale"
    )

    col1, col2 = st.columns([3, 1])

    with col1:
        city = st.selectbox(
            "Select Live Monitoring City",
            list(CITIES.keys())
        )

    with col2:
        st.write("")
        st.write("")

        if st.button("🔄 Refresh Data"):
            fetch_live_aqi.clear()

    try:

        with st.spinner("Fetching air quality data..."):
            data = fetch_live_aqi(city)

        current = data["current"]
        units = data["current_units"]

        if current.get("us_aqi") is None:
            st.warning("AQI data is currently unavailable.")
            return

        aqi = float(current["us_aqi"])

        category, color, advice = live_category(aqi)

        st.success("Air Quality API Connected")

        st.caption(
            "Data time (IST): "
            + current["time"].replace("T", " ")
        )

        # Overview cards

        c1, c2, c3 = st.columns(3)

        c1.metric("Current US AQI", round(aqi))
        c2.metric("Air Quality", category)
        c3.metric("Location", city)

        # Speedometer

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=aqi,

            title={
                "text": f"{city} - Current US AQI"
            },

            number={
                "font": {
                    "size": 60,
                    "color": color
                }
            },

            gauge={
                "axis": {
                    "range": [0, max(500, aqi)]
                },

                "bar": {
                    "color": color,
                    "thickness": 0.25
                },

                "steps": [
                    {"range": [0, 50], "color": "#22c55e"},
                    {"range": [50, 100], "color": "#eab308"},
                    {"range": [100, 150], "color": "#f97316"},
                    {"range": [150, 200], "color": "#ef4444"},
                    {"range": [200, 300], "color": "#a855f7"},
                    {"range": [300, max(500, aqi)], "color": "#881337"}
                ],

                "threshold": {
                    "line": {
                        "color": "white",
                        "width": 5
                    },
                    "value": aqi
                }
            }
        ))

        fig.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "white"}
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("🩺 Health Advisory")
        st.info(advice)

        # Pollutant concentrations

        st.divider()
        st.subheader("🏭 Current Pollutant Concentrations")

        pollutants = {
            "PM2.5": "pm2_5",
            "PM10": "pm10",
            "CO": "carbon_monoxide",
            "NO₂": "nitrogen_dioxide",
            "SO₂": "sulphur_dioxide",
            "O₃": "ozone"
        }

        columns = st.columns(3)

        for i, (name, key) in enumerate(
            pollutants.items()
        ):

            value = current.get(key)

            display = (
                f"{value:.1f} {units.get(key, '')}"
                if value is not None
                else "Unavailable"
            )

            columns[i % 3].metric(name, display)

        # Hourly AQI graph

        st.divider()
        st.subheader("📈 Previous 24 Hours AQI Trend")

        hourly = pd.DataFrame(data["hourly"])

        hourly["time"] = pd.to_datetime(
            hourly["time"]
        )

        now = pd.Timestamp(current["time"])

        hourly = hourly[
            (hourly["time"] <= now) &
            (hourly["time"] > now - pd.Timedelta(hours=24))
        ]

        fig = px.area(
            hourly,
            x="time",
            y="us_aqi",
            template="plotly_dark"
        )

        fig.update_traces(
            line_color="#4ade80",
            fillcolor="rgba(74,222,128,0.15)"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Time (IST)",
            yaxis_title="US AQI"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.download_button(
            "⬇ Download Live AQI Report",
            data=hourly.to_csv(index=False),
            file_name=f"{city}_Live_AQI.csv",
            mime="text/csv"
        )

        st.caption(
            "Source: [Open-Meteo](https://open-meteo.com/) "
            "and Copernicus Atmosphere Monitoring Service (CAMS)."
        )

        st.warning(
            "These are model-based estimates, not direct "
            "monitoring station measurements. US AQI differs "
            "from the Indian CPCB AQI scale."
        )

    except Exception as e:

        st.error(
            "Unable to fetch live AQI data. "
            "Check your internet connection."
        )

        st.caption(str(e))
