from datetime import timezone
from functools import lru_cache
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import AwareDatetime, BaseModel, ConfigDict
from models import estimate
from train import ROOT

app = FastAPI(
    title="BuildSense",
    description="Creation to last update, in minutes. Research snapshot.",
)


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Literal["Unit tests", "Wheel builder"]
    event: Literal["schedule", "pull_request", "push"]
    created_at: AwareDatetime


@lru_cache
def load():
    return joblib.load(ROOT / "artifacts/model.joblib")


@app.post("/estimate")
def predict(run: Run):
    data = run.model_dump()
    data["created_at"] = data["created_at"].astimezone(timezone.utc)
    model = load()
    fallback = hasattr(model, "lookup") and (run.name, run.event) not in model.lookup
    return {
        "minutes": float(estimate(model, pd.DataFrame([data]))[0]),
        "overall_fallback": fallback,
        "target": "created_to_last_update",
    }
