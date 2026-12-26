import unittest
import pandas as pd
from fastapi.testclient import TestClient
from api import app
from train import ROOT
from features import prepare, features, split
from models import GroupMedian, estimate

client = TestClient(app)
example = dict(name="Unit tests", event="schedule", created_at="2026-12-23T02:34:47Z")
runs = prepare(pd.read_csv(ROOT / "data/runs.csv"))


class Checks(unittest.TestCase):
    def test_snapshot(self):
        self.assertEqual(len(runs), 799)
        self.assertTrue(runs.id.is_unique)
        self.assertAlmostEqual(runs.minutes.iloc[0], 17 / 60)

    def test_cutoffs(self):
        tr, va, te = split(runs)
        self.assertEqual([len(tr), len(va), len(te)], [536, 141, 122])
        self.assertLess(tr.updated_at.max(), va.created_at.min())
        self.assertLess(va.updated_at.max(), te.created_at.min())

    def test_no_outcome_inputs(self):
        pd.testing.assert_frame_equal(
            features(runs), features(runs[["name", "event", "created_at"]])
        )

    def test_unseen_pair(self):
        model = GroupMedian().fit(runs, runs.minutes)
        row = pd.DataFrame([dict(name="Wheel builder", event="push")])
        self.assertEqual(estimate(model, row)[0], runs.minutes.median())

    def test_prediction(self):
        result = client.post("/estimate", json=example)
        self.assertAlmostEqual(result.json()["minutes"], 46.8)

    def test_validation(self):
        for edit in [
            dict(conclusion="success"),
            dict(event="unknown"),
            dict(created_at="2026-01-01"),
        ]:
            self.assertEqual(
                client.post("/estimate", json=example | edit).status_code, 422
            )
