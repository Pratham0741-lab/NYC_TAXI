# NYC Taxi Trips: What Drives Fares, Travel Time, Tips and Demand

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nyc-taxi-ml.streamlit.app)

**Live app:** [nyc-taxi-ml.streamlit.app](https://nyc-taxi-ml.streamlit.app)

This project looks at every yellow taxi trip in New York City in 2023 and 2024
(tens of millions of trips) and tries to answer a few everyday questions:

- How much will a trip cost?
- How long will it take?
- Will the passenger leave a tip?
- How many taxis will each part of the city need in the next 24 hours?
- Which parts of the city behave alike?
- Which trips look strange or wrong?

All the work is in four Jupyter notebooks. They are written for readers with no
technical background: every chart and every result is explained in plain English.
A small web app (`app.py`, built with Streamlit) lets you try the saved models and browse the results:
[open the live app](https://nyc-taxi-ml.streamlit.app).

## The notebooks

| Notebook | What it does |
|---|---|
| `notebooks/01_data_cleaning_and_exploration.ipynb` | Downloads the trip, zone, weather and holiday data. Removes broken trips and shows how many were removed and why. Explores when and where taxis are busiest, how weather and holidays matter, and who tips. Builds the extra columns the models need and shows the effect of scaling and column reduction. |
| `notebooks/02_predicting_fare_time_and_tips.ipynb` | Predicts the fare and the trip time with nine different models and compares them to a simple guess. Predicts whether a card-paying passenger will tip, deals with uneven answers, and checks whether the predicted chances can be trusted. |
| `notebooks/03_demand_areas_and_odd_trips.ipynb` | Predicts how many taxis each area needs for each of the next 24 hours, groups areas with similar weekly patterns and shows them on a map, and finds the strangest trips. |
| `notebooks/04_combined_models_and_final_summary.ipynb` | Combines the best models, shows what matters most for each prediction, gives one results table per task, a plain-English summary, saves the best models and includes a small demo. |

## Results at a glance

| Question | Best method | How good is it? (tested on 2024 trips it never saw) | Simple guess for comparison |
|---|---|---|---|
| How much will the trip cost? | XGBoost | Off by **$2.20** on average (explains 92% of fare differences) | Off by $11.25 |
| How long will it take? | XGBoost | Off by **3.3 minutes** on average | Off by 9.4 minutes |
| Will a card passenger tip? | CatBoost / LightGBM | Ranks tippers above non-tippers about **70-74%** of the time | 50% (coin flip) |
| How many taxis per area per hour tomorrow? | LightGBM | Off by **16.8%** of real demand | 23.3% ("same as last week") |
| Which areas behave alike? | K-means | **3 clear groups** of areas | - |
| Which trips look wrong? | 4 methods together | **99 trips** flagged by all four methods | - |

The models learn only from 2023 and are then tested on 2024, the way they would be used in real life.

## What we found (with charts)

All charts below come straight from the notebooks.

### 1. The data needed cleaning first

There were **79,479,946** taxi trips in 2023-2024. Of these, **3,607,278 (4.5%)** were broken and were removed:
trips that ended before they started, lasted over 3 hours, had zero distance or zero fare, went faster than
80 mph, or had obvious typing errors (one fare was over $335,000). The rest, **75,872,668 trips**, were used.
Trips grew by **7.4%** from 2023 to 2024.

### 2. When the city takes taxis

![Average trips per hour by day of the week and hour](data/charts/01_when_taxis_are_busy.png)

- The busiest time is **6 pm on weekdays** (about 7,400 trips per hour on average). The quietest is **4 am**
  (about 600 per hour).
- Tuesday to Thursday evenings are the busiest of the whole week. Late-night trips (after midnight) are far more
  common on Saturday and Sunday mornings, when people go home after a night out.
- Public holidays have about **23% fewer trips** than a normal day.

### 3. Where trips start

![Map of average pickups per day in each taxi zone](data/charts/02_pickups_map.png)

- Yellow taxis are mainly a **Manhattan and airport** service. The colour scale is logarithmic: the bright
  zones have thousands of pickups a day, while most of Staten Island and the outer Bronx have almost none.
- Only **75 of the 263 zones cover 98.6% of all trips**. The busiest single pickup zone is Upper East Side South.
- About **10% of all trips** start or end at an airport.

### 4. Weather matters less than you might think

![How rain, snow and temperature change the number of trips](data/charts/03_weather_effect.png)

- Rain raises demand only a little: about **+1%** more trips in light or heavy rain.
- Snow lowers it slightly (**-0.6%**). Very hot hours (over 30 °C) have about **+3.7%** more trips, and freezing
  hours about **-1.5%**.
- So the time of day and the place matter far more than the weather.

### 5. Who tips

![Tips by hour, by borough and by distance](data/charts/04_tips.png)

- **95% of card trips include a tip.** Cash tips are never recorded in the data, so all tip analysis uses card
  trips only.
- The tip is usually around **20% of the fare**. Fewer people tip in the early morning (around 4-6 am).
- Trips that start in Manhattan and Queens get much bigger tips (as a share of the fare) than trips from
  Brooklyn or the Bronx.

### 6. Predicting the fare and the trip time

![Average fare error of each model](data/charts/05_fare_model_comparison.png)

- Nine models were compared with a "always guess the average" baseline. Tree-based models (**XGBoost,
  LightGBM, Random Forest, CatBoost**) were clearly best. Straight-line models (Linear Regression, Ridge,
  Lasso) were weaker, but still far better than guessing.
- The best fare model is off by **$2.20** per trip on 2024 trips. The best trip-time model is off by
  **3.26 minutes**.
- Tuning the model settings helped only a little (about 2-3 cents per fare).

![Prediction errors by hour of the day](data/charts/06_errors_by_hour.png)

- Errors are smallest around 2 am, when roads are empty. Trip time is hardest to predict in the **afternoon rush**
  (around 3 pm), because traffic varies so much.
- Airport trips are harder to price (off by $3.06) than city trips ($2.11).

### 7. What the fare model relies on

![What pushes the fare prediction up or down](data/charts/07_what_drives_the_fare.png)

- **Distance is by far the most important input.** Next come whether it is an airport trip, the hour of the
  day, and where the trip starts and ends.
- In the right-hand chart, red dots (long distance) push the predicted fare up a lot, and blue dots (short
  distance) push it down. This matches common sense, which is a good sign that the model learned real patterns.

### 8. Will the passenger tip?

- Because 95.6% of card passengers tip, "always say tip" is already right 95.6% of the time. The real
  challenge is finding the few who do not tip.
- The best model (CatBoost) ranks a tipper above a non-tipper **69%** of the time in testing on 2023, and the
  tip models score about 0.73-0.74 on 2024.
- After moving the decision cut-off, the model finds **27% of non-tippers**, and it is right 67% of the time
  when it warns "no tip". Tipping is partly personal, so it can only be predicted modestly.
- Fixes for uneven answers (SMOTE, class weights) and for over- or under-confident chances (calibration)
  changed almost nothing.

### 9. Forecasting demand for the next day

![Predicted and real hourly demand at JFK Airport for one week](data/charts/08_demand_forecast_jfk.png)

- For each busy area, the model forecasts every hour of the next day, using only what is known at midnight.
- LightGBM is off by **9.8 trips per hour per area (16.8%)**, compared with 23.3% for the simple rule
  "same as this time last week". In the chart, the blue line (model) follows the black line (real) closely.
- Prophet, a well-known forecasting tool, did worse (**24.1%** error on the 3 busiest zones, against 13.6%
  for LightGBM).

### 10. Areas with similar weekly rhythms

![Average weekly pickup pattern of each group of areas](data/charts/09_weekly_patterns_by_group.png)

![Map of the three groups of areas](data/charts/10_area_groups_map.png)

Grouping the zones by their weekly pickup pattern gives three clear groups:

- **Business and busy central areas (including airports):** steady demand all day, every weekday.
- **Residential areas:** a sharp **morning rush** as people leave home for work. These are mostly in Brooklyn,
  Queens and upper Manhattan.
- **Nightlife areas:** quiet in the week, then **huge Friday and Saturday night peaks** (up to six times
  their normal level). These are a small set of zones in Lower Manhattan and nearby parts of Brooklyn.

### 11. Odd trips

- Four different methods looked for strange trips among 300,000 trips. **99 trips were flagged by all four.**
- The strangest trips usually have a fare but almost **no distance** (for example $70 for 0.01 miles at JFK
  Airport), or a very long time for a very short distance. These are most likely meter or data-entry errors,
  not real journeys.

### 12. Combining models

- Averaging or stacking the best fare models gave a **real but tiny gain** of about $0.017 per trip.
- For tips, combining models gave **no real gain** (the small difference could be luck).
- So a single well-tuned XGBoost or LightGBM model is the practical choice.

### What did not work

- Prophet for demand, straight-line models for trip time, PCA (it made predictions worse), DBSCAN (it could not
  separate the area groups), and the fixes for uneven tip answers. They are kept in the notebooks to show
  the comparison honestly.

## Data used

- **Taxi trips:** NYC Taxi & Limousine Commission yellow taxi records, one file per month, 2023 and 2024.
- **Zone names and map:** the official TLC taxi zone list and zone map.
- **Weather:** hourly New York weather from the free Open-Meteo history service.
- **Holidays:** the Python `holidays` package (US holidays).

Notebook 01 downloads everything into the `data` folder. Together with the cleaned and prepared
files saved by the notebooks, the `data` folder grows to about 2.5 GB. These big files are not stored
in this repository. Only the small files the web app needs are included (about 29 MB in total):

| Folder | What the app uses it for |
|---|---|
| `data/models` | The saved fare, trip time and tip models (from notebook 04) |
| `data/app` | Typical area busyness and typical weather for the trip predictor (from notebook 04) |
| `data/clean` | Only `zones.parquet` and `holidays.parquet` (from notebook 01) |
| `data/results` | The result tables shown on the Results page (from notebooks 02 and 03) |
| `data/charts` | The chart images shown in this README and on the Charts page |

## How to run it

1. Install Python 3.11 or newer.
2. Open a terminal in this folder and install the packages:

   ```
   pip install -r requirements-notebooks.txt
   ```

3. Start Jupyter:

   ```
   jupyter notebook
   ```

4. Open the notebooks in the `notebooks` folder and run them **in order** (01, 02, 03, 04),
   each from top to bottom. Each notebook uses files saved by the ones before it.

A computer with 16 GB of memory or more is recommended. Notebook 01 needs an internet
connection the first time it runs. On a fast multi-core computer, notebooks 01 and 03 take
roughly 10-20 minutes each, and notebooks 02 and 04 roughly 30-60 minutes each, because they
train many models.

## The web app

The app is live at **[nyc-taxi-ml.streamlit.app](https://nyc-taxi-ml.streamlit.app)**.

The app has three pages: **Predict a trip** (pick two zones, an hour, a distance and a date to get the
predicted fare, trip time and chance of a tip), **Results** (the result tables) and **Charts**. It uses
the same prediction steps as the demo at the end of notebook 04.

To run it on your computer:

```
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` lists only the app's packages, pinned to the versions the models were saved with
(a saved model may not load with other versions).

To put it online with [Streamlit Community Cloud](https://streamlit.io/cloud): sign in with GitHub,
click **Create app**, choose this repository, branch `main` and main file `app.py`, and under
**Advanced settings** pick **Python 3.11**. Then click **Deploy**.
