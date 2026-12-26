"""Recreate the training profile and explain the validation forest."""

import pandas as pd
import numpy as np
import shap
from features import features, prepare, split
from models import candidates
from train import ROOT


def explain(train, valid):
    forest = candidates()["Forest 3"]
    forest.fit(features(train), train.minutes)
    x = features(valid.iloc[[0]])
    values = shap.TreeExplainer(forest)(x)
    base = float(np.ravel(values.base_values)[0])
    terms = pd.Series(values.values[0], index=x.columns, name="minutes")
    assert np.isclose(base + terms.sum(), forest.predict(x)[0])
    print("Forest reference", base, "prediction", base + terms.sum())
    return terms


if __name__ == "__main__":
    train, valid, _ = split(prepare(pd.read_csv(ROOT / "data/runs.csv")))
    print(train.groupby(["name", "event"]).minutes.agg(["size", "median", "max"]))
    print(explain(train, valid))
