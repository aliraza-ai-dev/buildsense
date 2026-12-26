from pathlib import Path
import json
import pandas as pd
import joblib
from features import prepare, split
from models import candidates, compare, inputs, estimate, evaluate

ROOT = Path(__file__).resolve().parent


def run():
    raw = pd.read_csv(ROOT / "data/runs.csv")
    runs = prepare(raw)
    train, valid, test = split(runs)
    ranking = compare(train, valid)
    winner = ranking.index[0]
    history = pd.concat([train, valid])
    model = candidates()[winner]
    model.fit(inputs(model, history), history.minutes)
    pred = estimate(model, test)
    results = evaluate(test.minutes, pred)
    errors = test[["id", "name", "event", "conclusion", "minutes"]].copy()
    errors["prediction"] = pred
    errors["absolute_error"] = (test.minutes - pred).abs()
    folder = ROOT / "artifacts"
    folder.mkdir(exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    ranking.to_csv(folder / "validation.csv")
    errors.to_csv(folder / "errors.csv", index=False)
    report = {"winner": winner, "test": results, "n": len(test)}
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    run()
