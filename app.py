"""NYC Taxi web app: predict a trip with the saved models and browse the project's results.

Everything shown here comes from files saved by the notebooks; no number is typed by hand.
Run locally with:  streamlit run app.py
"""
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
MODELS, CLEAN, APP, RESULTS, CHARTS = (DATA / "models", DATA / "clean", DATA / "app",
                                       DATA / "results", DATA / "charts")
AIRPORTS = (1, 132, 138)  # Newark, JFK, LaGuardia (same as the notebooks)

# Same input columns as notebooks 02 and 04
NUM_COLS = ["distance_mi", "hour", "weekday", "month", "is_weekend", "is_holiday", "is_rush_hour",
            "is_airport_trip", "pu_lat", "pu_lon", "do_lat", "do_lon", "passenger_count",
            "temp_c", "precip_mm", "snow_cm", "wind_kmh",
            "area_trips_1h_before", "area_trips_1d_before", "area_trips_1w_before"]
CAT_COLS = ["pu_borough", "do_borough"]
FEATURES = NUM_COLS + CAT_COLS
TIP_FEATURES = NUM_COLS + ["fare", "tolls", "duration_min"] + CAT_COLS

st.set_page_config(page_title="NYC Taxi: fares, trip times and tips", page_icon="🚕", layout="wide")


@st.cache_resource
def load_models():
    return {name: joblib.load(MODELS / f"{name}_model.joblib") for name in ["fare", "trip_time", "tip"]}


@st.cache_data
def load_lookup_data():
    zones = pd.read_parquet(CLEAN / "zones.parquet")
    zones = zones[zones["zone_id"].between(1, 263) & zones["lat"].notna()].copy()
    zones["label"] = zones["zone_name"] + " (" + zones["borough"] + ")"
    holidays = set(pd.read_parquet(CLEAN / "holidays.parquet")["date"].dt.normalize())
    busy = pd.read_parquet(APP / "typical_busy.parquet").set_index(["zone_id", "h"])["trips"]
    weather = pd.read_csv(APP / "typical_weather.csv", index_col=0)["value"]
    return zones.set_index("zone_id"), holidays, busy, weather


@st.cache_data
def load_result(name):
    return pd.read_csv(RESULTS / name)


def predict_trip(pu_id, do_id, hour, distance_mi, day, passengers):
    """Same logic as predict_trip() in notebook 04."""
    models = load_models()
    zones, holidays, busy, weather = load_lookup_data()
    pu, do = zones.loc[pu_id], zones.loc[do_id]
    day = pd.Timestamp(day)
    weekday = day.day_of_week
    area_busy = busy.get((int(pu_id), hour), 0.0)
    row = {"distance_mi": distance_mi, "hour": hour, "weekday": weekday, "month": day.month,
           "is_weekend": int(weekday >= 5), "is_holiday": int(day in holidays),
           "is_rush_hour": int(weekday < 5 and (7 <= hour <= 9 or 16 <= hour <= 18)),
           "is_airport_trip": int(pu_id in AIRPORTS or do_id in AIRPORTS),
           "pu_lat": pu.lat, "pu_lon": pu.lon, "do_lat": do.lat, "do_lon": do.lon,
           "passenger_count": passengers, **weather.to_dict(),
           "area_trips_1h_before": area_busy, "area_trips_1d_before": area_busy,
           "area_trips_1w_before": area_busy,
           "pu_borough": pu.borough, "do_borough": do.borough}
    X = pd.DataFrame([row])
    fare = float(models["fare"].predict(X[FEATURES])[0])
    minutes = float(models["trip_time"].predict(X[FEATURES])[0])
    X["fare"], X["tolls"], X["duration_min"] = fare, 0.0, minutes
    tip_chance = float(models["tip"].predict_proba(X[TIP_FEATURES])[0, 1])
    return fare, minutes, tip_chance


def winner_table(df, score_col, lower_is_better=True, label=None):
    """Same as winner_table() in notebook 04."""
    t = df[["model", score_col]].copy().sort_values(score_col, ascending=lower_is_better).reset_index(drop=True)
    t["winner"] = ["*** best ***"] + [""] * (len(t) - 1)
    return t.rename(columns={score_col: label}) if label else t


st.title("🚕 NYC Yellow Taxi: fares, trip times and tips")
st.write("Machine-learning models trained on 2023 New York yellow taxi trips and tested on 2024 trips. "
         "All models and numbers come from the project's four Jupyter notebooks.")

page = st.sidebar.radio("Go to", ["Predict a trip", "Results", "Charts"])

if page == "Predict a trip":
    zones, _, _, _ = load_lookup_data()
    options = zones.sort_values("label").index.tolist()
    label = zones["label"].to_dict()
    default_pu = int(zones.index[zones.zone_name == "Upper East Side South"][0])
    default_do = int(zones.index[zones.zone_name == "Midtown Center"][0])

    st.header("Predict a trip")
    st.write("Pick a trip. The app predicts the fare, the trip time and the chance that a card-paying "
             "passenger leaves a tip. Things you do not choose (weather, how busy the area was) are filled "
             "in with typical values, exactly as in the demo at the end of notebook 04.")
    c1, c2 = st.columns(2)
    pu_id = c1.selectbox("Pickup zone", options, index=options.index(default_pu), format_func=label.get)
    do_id = c2.selectbox("Drop-off zone", options, index=options.index(default_do), format_func=label.get)
    c3, c4, c5, c6 = st.columns(4)
    distance = c3.number_input("Distance (miles)", min_value=0.1, max_value=100.0, value=2.0, step=0.1)
    hour = c4.slider("Hour of the day", 0, 23, 9)
    day = c5.date_input("Date", value=date(2024, 6, 12),
                        min_value=date(2023, 1, 1), max_value=date(2024, 12, 31))
    passengers = c6.number_input("Passengers", min_value=1, max_value=6, value=1)

    fare, minutes, tip_chance = predict_trip(pu_id, do_id, hour, distance, day, passengers)
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted fare", f"${fare:.2f}")
    m2.metric("Predicted trip time", f"{minutes:.0f} minutes")
    m3.metric("Chance of a tip (card)", f"{100 * tip_chance:.0f}%")
    st.caption("The fare is the meter fare only (no tolls, taxes or tip). Dates are limited to 2023-2024, "
               "the years the models know about.")

elif page == "Results":
    st.header("Results")
    fare_test, time_test = load_result("fare_test_2024.csv"), load_result("time_test_2024.csv")
    tip_test, demand_test = load_result("tips_test_2024.csv"), load_result("demand_test_2024.csv")
    fb, tb, db = fare_test.iloc[0], time_test.iloc[0], demand_test.iloc[0]
    k1, k2 = st.columns(2)
    k3, k4 = st.columns(2)
    k1.metric(f"Fare error on 2024 ({fb.model})", f"${fb['MAE ($)']:.2f}")
    k2.metric(f"Trip time error on 2024 ({tb.model})", f"{tb['MAE (min)']:.2f} min")
    k3.metric("Tip model ROC-AUC on 2024", f"{tip_test.iloc[0]['ROC-AUC']:.3f}")
    k4.metric(f"Demand error on 2024 ({db.model})", f"{db['% error (WAPE)']:.1f}%")

    st.subheader("Fare: average error in dollars (cross-validation on 2023, lower is better)")
    st.dataframe(winner_table(load_result("fare_cv.csv"), "MAE ($)", label="average error ($)").round(3),
                 hide_index=True)
    st.subheader("Trip time: average error in minutes (cross-validation on 2023, lower is better)")
    st.dataframe(winner_table(load_result("time_cv.csv"), "MAE (min)", label="average error (minutes)").round(3),
                 hide_index=True)
    st.subheader("Tips: ROC-AUC (cross-validation on 2023; 0.5 = coin flip, 1 = perfect)")
    st.dataframe(winner_table(load_result("tips_cv.csv"), "roc_auc", lower_is_better=False, label="ROC-AUC").round(3),
                 hide_index=True)
    st.subheader("Demand: average error in trips per hour per zone (2024, lower is better)")
    st.dataframe(winner_table(demand_test, "MAE (trips/hour)", label="average error (trips/hour)").round(3),
                 hide_index=True)
    st.subheader("Final test on 2024")
    st.write("Fare")
    st.dataframe(fare_test.round(3), hide_index=True)
    st.write("Trip time")
    st.dataframe(time_test.round(3), hide_index=True)
    st.write("Tips (card trips)")
    st.dataframe(tip_test.round(3), hide_index=True)

else:
    st.header("Charts")
    captions = {
        "01_when_taxis_are_busy.png": "When the city takes taxis: average trips per hour, by day and hour.",
        "02_pickups_map.png": "Where trips start: average pickups per day in each taxi zone.",
        "03_weather_effect.png": "How rain, snow and temperature change the number of trips.",
        "04_tips.png": "Card tips by hour, by pickup borough and by distance.",
        "05_fare_model_comparison.png": "Average fare error of each model (5-fold cross-validation).",
        "06_errors_by_hour.png": "Prediction errors by hour of the day (2024 test trips).",
        "07_what_drives_the_fare.png": "What pushes the fare prediction up or down (SHAP).",
        "08_demand_forecast_jfk.png": "Predicted vs real hourly demand at JFK Airport, one week in March 2024.",
        "09_weekly_patterns_by_group.png": "Average weekly pickup pattern of each group of areas.",
        "10_area_groups_map.png": "The three groups of taxi zones on a map.",
    }
    for name, caption in captions.items():
        st.subheader(caption)
        st.image(str(CHARTS / name), width="stretch")
