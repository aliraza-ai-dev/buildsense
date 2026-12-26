# BuildSense | Estimating GitHub Actions turnaround

How much time should a developer budget for a GitHub Actions run at creation? This experiment compares a single historical median with workflow-specific estimates, Ridge and random forests on two scikit-learn workflows.

**The trigger mattered.** In training, Wheel builder had a median of 11 seconds for pull requests and 50.52 minutes for scheduled runs. A single estimate pooled two very different populations.

## Reproduce the experiment

From this directory, create and activate a Python 3.12 virtual environment. The frozen CSV is included. Training and tests need no GitHub credentials or network access after installation.

```sh
python -m pip install -r requirements.txt
python train.py
python -m unittest -v
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs and try POST /estimate with this historical replay.

```json
{"name":"Unit tests","event":"schedule","created_at":"2026-12-23T02:34:47Z"}
```

Expected estimate is 46.8 minutes. The eleven completed training and validation records for that pair determine the median. [Run 51229410989](https://github.com/scikit-learn/scikit-learn/actions/runs/51229410989) recorded 28.75 minutes in the snapshot. A previously unseen pairing of supported categories falls back to the overall median and sets overall_fallback. Unknown categories are rejected. Restart the API after retraining to clear its model cache.

## What the clock measures

Minutes from created_at to updated_at for completed first attempts, including failed and cancelled runs. This includes possible queuing and metadata updates. It does not measure runner CPU time, exact completion or the time to a successful build. A workflow may finish quickly because individual jobs never ran. The archive reflects final known attempt counts, which introduces retrospective selection. No conclusion, attempt count, run ID or end timestamp enters the prediction.

## Data and split

[Public workflow runs](https://api.github.com/repos/scikit-learn/scikit-learn/actions/workflows/176496170/runs?per_page=100&page=1) from scikit-learn/scikit-learn. The snapshot spans 9–26 December 2026 UTC. Unit tests (176496170) and Wheel builder (1878380) each supply four pages of 100 records, with only eight metadata fields retained. One retry was excluded. The workflows cover slightly different dates. The archive is a convenience sample.

Use python collect.py for a separate data/fresh.csv from the moving API. Page overlap and rate limits are possible. Review duplicates, workflow names and cutoff dates before using new data. This command leaves the reproducible training file unchanged.

Training requires an update before Dec 20 (536 rows). Validation requires creation on or after Dec 20 and update before Dec 23 (141). Test runs start on or after Dec 23 (122). Boundaries are midnight UTC. The validation MAE selected the grouped median (5.22 min) ahead of the best forest (7.96). The final model used all 677 pre-test rows.

| Holdout estimator | MAE min | RMSE min | R² |
| --- | ---: | ---: | ---: |
| Overall median | 15.75 | 23.94 | -0.717 |
| Workflow and trigger median | 6.29 | 11.69 | 0.591 |

Unit tests had a 10.27-minute MAE compared with 1.90 for Wheel builder. The short holdout cannot establish performance on a different repository or after workflow changes. Validate against job completion timestamps and a later month before operational use.

## Files and checks

- features.py implements cleaning, label creation, calendar features and temporal boundaries.
- models.py keeps all six candidate settings and the scoring rule together.
- train.py regenerates artifacts/validation.csv, errors.csv, report.json and a local model.joblib. Only load trusted artifacts. The binary is excluded from source control.
- api.py serves the estimator. test_project.py checks snapshot parity, time ordering, feature isolation, fallback and API behavior.
- Optional python -m pip install shap==0.54.1 followed by python analysis.py prints the group profile and a local SHAP explanation for the competing forest. The selected estimator is directly interpretable.

For a local Docker build, run docker build -t buildsense . then docker run --rm -p 127.0.0.1:8000:8000 buildsense. The image trains and tests the model during build. This is a local research API with no authentication or monitoring.

## Related work

[RepoPulse](https://github.com/aliraza-ai-dev/repopulse) examines time to first external pull request review in the same repository.
