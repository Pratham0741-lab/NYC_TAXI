# NYC Taxi Trips: What Drives Fares, Travel Time, Tips and Demand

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

## The notebooks

| Notebook | What it does |
|---|---|
| `notebooks/01_data_cleaning_and_exploration.ipynb` | Downloads the trip, zone, weather and holiday data. Removes broken trips and shows how many were removed and why. Explores when and where taxis are busiest, how weather and holidays matter, and who tips. Builds the extra columns the models need and shows the effect of scaling and column reduction. |
| `notebooks/02_predicting_fare_time_and_tips.ipynb` | Predicts the fare and the trip time with nine different models and compares them to a simple guess. Predicts whether a card-paying passenger will tip, deals with uneven answers, and checks whether the predicted chances can be trusted. |
| `notebooks/03_demand_areas_and_odd_trips.ipynb` | Predicts how many taxis each area needs for each of the next 24 hours, groups areas with similar weekly patterns and shows them on a map, and finds the strangest trips. |
| `notebooks/04_combined_models_and_final_summary.ipynb` | Combines the best models, shows what matters most for each prediction, gives one results table per task, a plain-English summary, saves the best models and includes a small demo. |

## Data used

- **Taxi trips:** NYC Taxi & Limousine Commission yellow taxi records, one file per month, 2023 and 2024.
- **Zone names and map:** the official TLC taxi zone list and zone map.
- **Weather:** hourly New York weather from the free Open-Meteo history service.
- **Holidays:** the Python `holidays` package (US holidays).

Notebook 01 downloads everything into the `data` folder. Together with the cleaned and prepared
files saved by the notebooks, the `data` folder grows to about 2.5 GB.

## How to run it

1. Install Python 3.10 or newer.
2. Open a terminal in this folder and install the packages:

   ```
   pip install -r requirements.txt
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
