import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from features import features


class GroupMedian:
    def fit(self, rows, y):
        self.lookup = y.groupby([rows.name, rows.event]).median()
        self.fallback = y.median()
        return self

    def predict(self, rows):
        return np.array(
            [self.lookup.get(key, self.fallback) for key in zip(rows.name, rows.event)]
        )


def candidates():
    options = {
        "Overall median": DummyRegressor(strategy="median"),
        "Group median": GroupMedian(),
        "Ridge": Ridge(alpha=1),
    }
    for leaf in [3, 15, 40]:
        options[f"Forest {leaf}"] = RandomForestRegressor(
            n_estimators=120, min_samples_leaf=leaf, random_state=42
        )
    return options


def inputs(model, rows):
    if isinstance(model, GroupMedian):
        return rows[["name", "event"]]
    return features(rows)


def estimate(model, rows):
    return np.maximum(0, model.predict(inputs(model, rows)))


def compare(train, valid):
    scores = {}
    for name, model in candidates().items():
        model.fit(inputs(model, train), train.minutes)
        scores[name] = mean_absolute_error(valid.minutes, estimate(model, valid))
    return pd.Series(scores, name="validation_mae").sort_values()


def evaluate(actual, pred):
    return {
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        "R2": r2_score(actual, pred),
    }
