import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

train = pd.read_csv("train-test.csv")
validation = pd.read_csv("validation.csv")
december = pd.read_csv("december-chart-inputs.csv")

# Keep usable training rows and remove extreme target outliers.
train = train.dropna(subset=["weight", "posted_rate"]).copy()
low = train["posted_rate"].quantile(0.01)
high = train["posted_rate"].quantile(0.99)
train = train[train["posted_rate"].between(low, high)].copy()

for frame in (train, validation, december):
    frame["date"] = pd.to_datetime(frame["date"])

# Build one city -> coordinates lookup from the training data.
pickup_locations = train[["pickup", "pickup_lat", "pickup_lon"]].rename(
    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
)
delivery_locations = train[["delivery", "delivery_lat", "delivery_lon"]].rename(
    columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
)
city_coordinates = pd.concat([pickup_locations, delivery_locations]).groupby("city")[["lat", "lon"]].median()


def add_missing_coordinates(df):
    df = df.copy()

    if "pickup_lat" not in df.columns:
        df["pickup_lat"] = df["pickup"].map(city_coordinates["lat"])
        df["pickup_lon"] = df["pickup"].map(city_coordinates["lon"])

    if "delivery_lat" not in df.columns:
        df["delivery_lat"] = df["delivery"].map(city_coordinates["lat"])
        df["delivery_lon"] = df["delivery"].map(city_coordinates["lon"])

    return df


def make_features(df, use_quote=True):
    df = add_missing_coordinates(df)
    x = pd.DataFrame(index=df.index)

    # Core shipment characteristics
    x["distance"] = df["distance"]
    x["weight"] = df["weight"]
    x["pickup_lat"] = df["pickup_lat"]
    x["pickup_lon"] = df["pickup_lon"]
    x["delivery_lat"] = df["delivery_lat"]
    x["delivery_lon"] = df["delivery_lon"]

    # Useful physical interactions
    x["weight_tons"] = df["weight"] / 2000.0
    x["ton_miles"] = df["distance"] * x["weight_tons"]

    # simple one-hot columns with fixed names
    for equipment in ["Dry Van", "Flatbed", "Reefer"]:
        x["equipment_" + equipment.replace(" ", "_")] = (
            df["equipment"].astype(str) == equipment
        ).astype(int)

    # quote_signal helped held-out accuracy but was not available for December predictions.
    if use_quote and "quote_signal" in df.columns:
        x["quote_signal"] = df["quote_signal"]

    # Day-of-week, cyclically encoded 
    day_of_week = df["date"].dt.dayofweek
    x["dow_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    x["dow_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    return x


# Time based split 80/20
split_date = train["date"].quantile(0.80)
train_mask = train["date"] <= split_date
test_mask = train["date"] > split_date

X = make_features(train, use_quote=True)
y = train["posted_rate"]

# Impute using TRAINING medians only.
medians = X.loc[train_mask].median()
X = X.fillna(medians)

def score_model(name, model, features):
    train_x = features.loc[train_mask]
    test_x = features.loc[test_mask]
    fill = train_x.median()
    train_x = train_x.fillna(fill)
    test_x = test_x.fillna(fill)

    model.fit(train_x, y.loc[train_mask])
    train_pred = model.predict(train_x)
    test_pred = model.predict(test_x)

    return [
        name,
        r2_score(y.loc[train_mask], train_pred),
        r2_score(y.loc[test_mask], test_pred),
        mean_absolute_error(y.loc[test_mask], test_pred),
        np.sqrt(mean_squared_error(y.loc[test_mask], test_pred))
    ]


def hgb():
    return HistGradientBoostingRegressor(
        max_iter=150, max_leaf_nodes=31, learning_rate=0.08,
        l2_regularization=1.0, random_state=42
    )


# Compare three tree models using the same selected features.
model_results = [
    score_model("Hist Gradient Boosting", hgb(), X),
    score_model(
        "Gradient Boosting",
        GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=5,
            min_samples_split=5, min_samples_leaf=2, random_state=42
        ),
        X
    ),
    score_model(
        "Random Forest",
        RandomForestRegressor(
            n_estimators=150, max_depth=20, min_samples_split=5,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        X
    )
]

print("\nMODEL COMPARISON")
print("-" * 75)
print(f"{'Model':<24} {'Train R2':>9} {'Test R2':>9} {'MAE':>10} {'RMSE':>10}")
for name, train_r2, test_r2, mae, rmse in model_results:
    print(f"{name:<24} {train_r2:>9.4f} {test_r2:>9.4f} ${mae:>8.2f} ${rmse:>8.2f}")


# Ablation tests: same model and same future holdout, different feature groups.
freight = make_features(train, use_quote=False)

ablation_sets = {
    "Freight only": freight,
    "Market only": train[["market_index"]].copy(),
    "Quote only": train[["quote_signal"]].copy(),
    "Market + Quote": train[["market_index", "quote_signal"]].copy(),
    "Freight + Market": pd.concat([freight, train[["market_index"]]], axis=1),
    "Freight + Quote": make_features(train, use_quote=True),
    "Freight + Both": pd.concat(
        [make_features(train, use_quote=True), train[["market_index"]]], axis=1
    ),
    "Freight + Quote (no DOW)": make_features(train, use_quote=True).drop(
        columns=["dow_sin", "dow_cos"]
    ),
}

print("\nABLATION TEST")
print("-" * 75)
print(f"{'Features':<24} {'Train R2':>9} {'Test R2':>9} {'MAE':>10} {'RMSE':>10}")

for name, features in ablation_sets.items():
    result = score_model(name, hgb(), features)
    _, train_r2, test_r2, mae, rmse = result
    print(f"{name:<24} {train_r2:>9.4f} {test_r2:>9.4f} ${mae:>8.2f} ${rmse:>8.2f}")

print()

model = HistGradientBoostingRegressor(
    max_iter=150,
    max_leaf_nodes=31,
    learning_rate=0.08,
    l2_regularization=1.0,
    random_state=42
)

model.fit(X.loc[train_mask], y.loc[train_mask])

test_pred = model.predict(X.loc[test_mask])

print("\nMODEL RESULTS")
print("-" * 50)
print(f"R2:   {r2_score(y.loc[test_mask], test_pred):.4f}")
print(f"MAE:  ${mean_absolute_error(y.loc[test_mask], test_pred):.2f}")
print(f"RMSE: ${np.sqrt(mean_squared_error(y.loc[test_mask], test_pred)):.2f}")

# train final model
final_medians = X.median()
X_final = X.fillna(final_medians)

final_model = HistGradientBoostingRegressor(
    max_iter=150,
    max_leaf_nodes=31,
    learning_rate=0.08,
    l2_regularization=1.0,
    random_state=42
)
final_model.fit(X_final, y)

# Validation predictions
X_val = make_features(validation, use_quote=True)
X_val = X_val.reindex(columns=X_final.columns)
X_val = X_val.fillna(final_medians)

validation_pred = np.maximum(final_model.predict(X_val), 1.0)

pd.DataFrame({
    "load_id": validation["load_id"],
    "predicted_rate": validation_pred
}).to_csv("validation_predictions.csv", index=False)

# December predictions
X_dec = make_features(december, use_quote=False)
X_dec = X_dec.reindex(columns=X_final.columns)

if "quote_signal" in X_dec.columns:
    X_dec["quote_signal"] = final_medians["quote_signal"]

X_dec = X_dec.fillna(final_medians)

december_pred = np.maximum(final_model.predict(X_dec), 1.0)

december_output = december.copy()
december_output["date"] = december_output["date"].dt.strftime("%Y-%m-%d")
december_output["predicted_rate"] = december_pred
december_output.to_csv("december-chart-inputs.csv", index=False)

print("\nSaved:")
print("  validation_predictions.csv")
print("  december-chart-inputs.csv")