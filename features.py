import numpy as np
import pandas as pd


def prepare(raw):
    runs = raw.drop_duplicates("id").copy()
    for column in ["created_at", "updated_at"]:
        runs[column] = pd.to_datetime(runs[column], utc=True, errors="coerce")
    keep = (runs.status == "completed") & (runs.run_attempt == 1)
    runs = runs.loc[keep].sort_values("created_at").copy()
    runs["minutes"] = (runs.updated_at - runs.created_at).dt.total_seconds() / 60
    return runs.loc[runs.minutes.gt(0)].reset_index(drop=True)


def features(rows):
    clock = rows.created_at.dt
    angle = 2 * np.pi * (clock.hour + clock.minute / 60) / 24
    return pd.DataFrame(
        {
            "unit": rows.name.eq("Unit tests").astype(int),
            "scheduled": rows.event.eq("schedule").astype(int),
            "push": rows.event.eq("push").astype(int),
            "weekend": (clock.dayofweek >= 5).astype(int),
            "sin_time": np.sin(angle),
            "cos_time": np.cos(angle),
        }
    )


def split(runs):
    start = pd.Timestamp("2026-12-20", tz="UTC")
    cutoff = pd.Timestamp("2026-12-23", tz="UTC")
    train = runs[runs.updated_at < start]
    valid = runs[(runs.created_at >= start) & (runs.updated_at < cutoff)]
    test = runs[runs.created_at >= cutoff]
    return train, valid, test
