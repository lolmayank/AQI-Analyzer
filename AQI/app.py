from live_aqi import show_live_aqi
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# PAGE CONFIGURATION

st.set_page_config(
    page_title="AQI Analyzer 2.0",
    page_icon="🌍",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# PREMIUM DESIGN

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #061610, #090e16);
    color: white;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stSidebar"] {
    background: #0c1c16;
}
h1, h2, h3 {
    color: #c1f7da !important;
}
.hero {
    font-size: 52px;
    font-weight: 900;
    letter-spacing: 3px;
    background: linear-gradient(90deg, #86efac, #c4b5fd);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.author {
    color: #c4b5fd;
    font-size: 20px;
    font-weight: bold;
    font-style: italic;
}
[data-testid="stMetric"] {
    background: #142a21;
    border: 1px solid #315b46;
    border-radius: 18px;
    padding: 20px;
}
.stButton > button {
    background: #183c2c;
    color: white;
    border: 1px solid #4ade80;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# LOAD DATASET

@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "dataset/aqi_data.csv")

    df.columns = [
        c.strip().lower() for c in df.columns
    ]

    df = df.rename(columns={
        "index value": "aqi",
        "air quality": "aqi_category"
    })

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df["aqi"] = pd.to_numeric(
        df["aqi"], errors="coerce"
    )

    df = df.dropna(
        subset=["date", "city", "aqi"]
    )

    df["city"] = df["city"].astype(str).str.strip()

    df = df[df["aqi"].between(0, 500)]

    return df.sort_values("date")


@st.cache_resource
def load_model():
    return joblib.load(
        BASE / "model/aqi_model.pkl"
    )


try:
    df = load_data()
    model_data = load_model()
    model = model_data["model"]

except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

if df.empty:
    st.error("No valid AQI records found.")
    st.stop()

# AQI CLASSIFICATION

def classify(aqi):

    if aqi <= 50:
        return "Good", "#22c55e", "Air quality is good."

    elif aqi <= 100:
        return (
            "Satisfactory",
            "#84cc16",
            "Sensitive individuals should take care."
        )

    elif aqi <= 200:
        return (
            "Moderate",
            "#eab308",
            "Sensitive individuals should reduce prolonged outdoor exertion."
        )

    elif aqi <= 300:
        return (
            "Poor",
            "#f97316",
            "Reduce prolonged outdoor activities."
        )

    elif aqi <= 400:
        return (
            "Very Poor",
            "#ef4444",
            "Avoid prolonged outdoor exertion."
        )

    else:
        return (
            "Severe",
            "#b91c1c",
            "Avoid outdoor physical activity and follow official health advisories."
        )

# AQI SPEEDOMETER

def gauge(aqi, title):

    category, color, advice = classify(aqi)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=aqi,

        title={
            "text": title,
            "font": {"size": 22}
        },

        number={
            "font": {
                "size": 60,
                "color": color
            }
        },

        gauge={
            "axis": {"range": [0, 500]},

            "bar": {
                "color": color,
                "thickness": 0.25
            },

            "bgcolor": "#101c19",
            "borderwidth": 0,

            "steps": [
                {"range": [0, 50], "color": "#166534"},
                {"range": [50, 100], "color": "#65a30d"},
                {"range": [100, 200], "color": "#ca8a04"},
                {"range": [200, 300], "color": "#ea580c"},
                {"range": [300, 400], "color": "#dc2626"},
                {"range": [400, 500], "color": "#7f1d1d"}
            ],

            "threshold": {
                "line": {
                    "color": "white",
                    "width": 5
                },
                "thickness": 0.8,
                "value": aqi
            }
        }
    ))

    fig.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        margin=dict(l=30, r=30, t=60, b=10)
    )

    return fig

# AI PREDICTION

def predict_aqi(history, date):

    date = pd.Timestamp(date)

    inputs = pd.DataFrame([{
        "year": date.year,
        "month": date.month,
        "day_of_week": date.dayofweek,
        "day_of_year": date.dayofyear,
        "lag_1": history[-1],
        "lag_7": history[0],
        "rolling_7": sum(history) / 7
    }])

    inputs = inputs[model_data["features"]]

    prediction = model.predict(inputs)[0]

    return round(max(0, min(500, prediction)))

# SIDEBAR

st.sidebar.title("🌍 AQI Analyzer")
st.sidebar.caption("AI Monitoring System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Live AQI",
        "AI Prediction",
        "Manual Analyzer",
        "Pollution Analysis",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

cities = sorted(df["city"].unique())

default_city = next(
    (c for c in cities if c.lower() == "delhi"),
    cities[0]
)

city = st.sidebar.selectbox(
    "Select City",
    cities,
    index=cities.index(default_city)
)

city_df = df[df["city"] == city].copy()

city_df = city_df.drop_duplicates(
    subset=["date"], keep="last"
).sort_values("date")

st.sidebar.divider()
st.sidebar.success("System Running")
st.sidebar.caption("Version 2.0")
st.sidebar.markdown("### Project Team")
st.sidebar.markdown("**Team Leader:** Mayank Gaur")
st.sidebar.markdown("**Team Members:**")
st.sidebar.markdown("- Vansh Yadav")
st.sidebar.markdown("- Armaan Khan")

# HEADER

st.markdown(
    '<div class="hero">AQI ANALYZER</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="author">
    Team Leader: Mayank Gaur
</div>
<div style="color:#c4b5fd;font-size:17px;">
    Team Members: Vansh Yadav & Armaan Khan
</div>
""", unsafe_allow_html=True)

st.caption(
    "AI-Based Air Quality Analysis & Prediction System"
)

st.divider()

# DASHBOARD

if page == "Dashboard":

    latest = city_df.iloc[-1]
    aqi = float(latest["aqi"])

    category, color, advice = classify(aqi)

    st.subheader(f"📍 {city} — Air Quality Overview")

    st.caption(
        f"Recorded date: {latest['date'].date()}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Recorded AQI", round(aqi))
    c2.metric("Air Quality", category)
    c3.metric("Total Records", len(city_df))

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            gauge(aqi, f"{city} AQI"),
            use_container_width=True
        )

        st.markdown(
            f"<h2 style='text-align:center;color:{color}'>"
            f"{category}</h2>",
            unsafe_allow_html=True
        )

    with right:

        st.subheader("🩺 Health Advisory")
        st.info(advice)

        st.subheader("Primary Pollutant")

        st.write(
            latest.get(
                "prominent pollutant",
                "Not available"
            )
        )

        st.subheader("Monitoring Stations")

        st.write(
            latest.get(
                "no. stations",
                "Not available"
            )
        )

    st.divider()

    st.subheader("📈 Historical AQI Trends")

    days = st.select_slider(
        "Select Time Range",
        options=[7, 30, 60, 90, 180, 365],
        value=30
    )

    cutoff = latest["date"] - pd.Timedelta(
        days=days - 1
    )

    chart_data = city_df[
        city_df["date"] >= cutoff
    ]

    fig = px.area(
        chart_data,
        x="date",
        y="aqi",
        template="plotly_dark"
    )

    fig.update_traces(
        line_color="#4ade80",
        fillcolor="rgba(74,222,128,0.15)"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.download_button(
        "⬇ Download AQI Report",
        chart_data.to_csv(index=False),
        file_name=f"{city}_AQI_Report.csv",
        mime="text/csv"
    )

    st.caption(
        "Historical data only. Not live AQI readings."
    )

# AI PREDICTION PAGE

elif page == "Live AQI":

    show_live_aqi()
    
elif page == "AI Prediction":

    st.subheader("🤖 AI AQI Prediction")

    st.info(
        "Random Forest model trained on Delhi data."
    )

    if city.lower() != "delhi":
        st.warning(
            "Select Delhi to use the AI prediction model."
        )
        st.stop()

    mode = st.radio(
        "Prediction Mode",
        ["Historical Prediction", "Custom Prediction"],
        horizontal=True
    )

    if mode == "Historical Prediction":

        history = model_data["history"]

        last_date = pd.Timestamp(
            model_data["last_date"]
        )

        date = last_date + pd.Timedelta(days=1)

        expected = pd.date_range(
            end=last_date, periods=7
        )

        actual = city_df["date"].tail(7)

        if list(actual) != list(expected):
            st.warning(
                "Missing historical dates. Use Custom Prediction."
            )
            st.stop()

        prediction = predict_aqi(history, date)

        category, color, advice = classify(prediction)

        st.write(f"Prediction date: {date.date()}")

        st.plotly_chart(
            gauge(prediction, "AI Predicted AQI"),
            use_container_width=True
        )

        st.success(f"Predicted Category: {category}")
        st.info(advice)

    else:

        st.write(
            "Enter seven consecutive daily AQI readings, oldest first."
        )

        date = st.date_input("Prediction Date")

        history = []

        columns = st.columns(4)

        for i in range(7):

            with columns[i % 4]:

                reading_date = (
                    pd.Timestamp(date)
                    - pd.Timedelta(days=7-i)
                )

                value = st.number_input(
                    str(reading_date.date()),
                    min_value=0,
                    max_value=500,
                    value=100,
                    key=f"day{i}"
                )

                history.append(value)

        if st.button("Generate AI Prediction"):

            prediction = predict_aqi(history, date)

            category, color, advice = classify(prediction)

            st.plotly_chart(
                gauge(prediction, "AI Predicted AQI"),
                use_container_width=True
            )

            st.success(
                f"Predicted AQI: {prediction} — {category}"
            )

            st.info(advice)

    st.caption(
        "Experimental AI prediction. Not an official forecast. "
        "Accuracy may decline outside the training period."
    )

# MANUAL ANALYZER

elif page == "Manual Analyzer":

    st.subheader("🎯 Interactive AQI Analyzer")

    aqi = st.slider(
        "Enter AQI Value",
        min_value=0,
        max_value=500,
        value=150
    )

    category, color, advice = classify(aqi)

    st.plotly_chart(
        gauge(aqi, "Manual AQI Reading"),
        use_container_width=True
    )

    st.markdown(
        f"<h2 style='text-align:center;color:{color}'>"
        f"{category}</h2>",
        unsafe_allow_html=True
    )

    st.subheader("Health Recommendations")
    st.info(advice)

    st.caption(
        "Manual analysis uses AQI classification rules."
    )

# POLLUTION ANALYSIS

elif page == "Pollution Analysis":

    st.subheader(f"🏭 Pollution Analysis — {city}")

    if "prominent pollutant" in city_df.columns:

        pollutants = (
            city_df["prominent pollutant"]
            .dropna()
            .astype(str)
            .str.strip()
            .value_counts()
            .head(10)
            .rename_axis("Pollutant")
            .reset_index(name="Frequency")
        )

        if not pollutants.empty:

            fig = px.bar(
                pollutants,
                x="Pollutant",
                y="Frequency",
                color="Frequency",
                color_continuous_scale="Greens",
                template="plotly_dark"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

    st.subheader("AQI Category Distribution")

    categories = city_df["aqi"].apply(
        lambda x: classify(x)[0]
    ).value_counts().reset_index()

    categories.columns = ["Category", "Days"]

    fig = px.pie(
        categories,
        names="Category",
        values="Days",
        hole=0.55,
        template="plotly_dark",
        color="Category",
        color_discrete_map={
            "Good": "#22c55e",
            "Satisfactory": "#84cc16",
            "Moderate": "#eab308",
            "Poor": "#f97316",
            "Very Poor": "#ef4444",
            "Severe": "#b91c1c"
        }
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.caption(
        "Pollutant frequency shows historical occurrences, "
        "not measured pollutant concentrations."
    )

# MODEL PERFORMANCE

elif page == "Model Performance":

    st.subheader("📊 AI Model Evaluation")

    metrics = model_data["metrics"]

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{metrics['MAE']:.2f}")
    c2.metric("RMSE", f"{metrics['RMSE']:.2f}")
    c3.metric("R² Score", f"{metrics['R2']:.3f}")

    st.markdown("""
    ### Model Information

    - Algorithm: Random Forest Regression
    - Learning Type: Supervised Learning
    - Training Data: 80%
    - Testing Data: 20%
    - Training City: Delhi

    ### Evaluation Metrics

    - MAE: Mean Absolute Error
    - RMSE: Root Mean Squared Error
    - R²: Coefficient of Determination
    """)

    if hasattr(model, "feature_importances_"):

        importance = pd.DataFrame({
            "Feature": model_data["features"],
            "Importance": model.feature_importances_
        }).sort_values("Importance")

        fig = px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            template="plotly_dark"
        )

        fig.update_traces(marker_color="#4ade80")

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.subheader("Feature Importance")

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.caption(
        "Training uses previous available records, "
        "which may not always be consecutive days."
    )

# ABOUT PROJECT

elif page == "About Project":

    st.subheader("ℹ️ About AQI Analyzer")

    st.markdown("""
    ### Project Overview

    AQI Analyzer is an Artificial Intelligence project
    designed to analyze air quality and predict AQI
    using machine learning.

    ### Objectives

    - Spread awareness about air pollution.
    - Analyze historical AQI trends.
    - Predict AQI using Random Forest.
    - Provide general health recommendations.
    - Present interactive data visualizations.

    ### Technologies Used

    Python, Pandas, NumPy, Scikit-learn,
    Streamlit, Plotly and Joblib.

    ### Dataset

    Historical Indian AQI bulletins compiled
    from CPCB records.

    ### Limitations

    - Historical data, not live monitoring.
    - AI predictions are intended for Delhi.
    - Individual pollutant concentrations
      are not available.

   ### Project Team

**Team Leader:** Mayank Gaur

**Team Members:**
- Vansh Yadav
- Armaan Khan

Class XII — Artificial Intelligence

Academic Session 2026–27
    """)

# FOOTER

# FOOTER

st.divider()

st.markdown("""
<div style="text-align:center;color:#94a3b8;">
    <b>AQI ANALYZER 2.0 | AI PROJECT 2026–27</b>
    <br><br>
    Designed & Developed by Team AQI Analyzer
    <br>
    <b>Team Leader:</b> Mayank Gaur
    <br>
    <b>Team Members:</b> Vansh Yadav & Armaan Khan
</div>
""", unsafe_allow_html=True)
# FOOTER
# FOOTER

st.divider()

st.markdown("""
<div style="text-align:center;color:#94a3b8;">
    <b>AQI ANALYZER 2.0 | AI PROJECT 2026–27</b>
    <br><br>
    Designed & Developed by Team AQI Analyzer
    <br>
    <b>Team Leader:</b> Mayank Gaur
    <br>
    <b>Team Members:</b> Vansh Yadav & Armaan Khan
</div>
""", unsafe_allow_html=True)