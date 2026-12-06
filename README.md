# thyroid-cds

Decision support for thyroid hormone testing and titration, built on MIMIC-III (development) and
MIMIC-IV (external validation). **MIMIC data and every model trained on it fall under the
PhysioNet credentialed data use agreement.** `data/` is gitignored. Keep data, models and images
on your own machine.

## Risk API (Arm 2: will the next TSH be out of range?)

`service/` is a FastAPI app that loads the saved XGBoost + isotonic model once at startup.

| Endpoint | Description |
|---|---|
| `GET /health` | `{"status": "ok", ...}` once the model is loaded |
| `POST /predict` | One TSH result drawn while the patient is on levothyroxine. Returns the calibrated risk that the next TSH (28–365 days later) falls outside 0.27–4.2 mIU/L, the guideline-rule flag, and the top-5 TreeSHAP contributions (log-odds). Invalid input returns 422. |

Required fields: `tsh`, `current_dose_mcg`, `age`, `female`. Optional fields default to
missing/false. The full schema is at `http://127.0.0.1:8000/docs`.

### Run locally (venv)

```bash
pip install -e ".[service,dev]" httpx
THYROID_MODEL_DIR=data/processed/results/model uvicorn service.app:app --host 127.0.0.1 --port 8000

curl -s -X POST 127.0.0.1:8000/predict -H 'content-type: application/json' \
  -d '{"tsh": 6.8, "prev_tsh": 3.1, "days_since_prev_tsh": 90, "current_dose_mcg": 75, "age": 64, "female": true}'
```

### Run with Docker (local only)

The image holds **code only**. `.dockerignore` excludes `data/`, and the model is mounted
read-only when the container starts. Do not push this image or the model to any registry.

```bash
docker build -t thyroid-cds-api:local .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/data/processed/results/model:/models:ro" thyroid-cds-api:local
```

### Tests, metrics, load test

```bash
pytest -q                                   # pipeline + service tests; the real-model test skips without data/
python scripts/measure_metrics.py           # -> data/processed/results/extra_metrics.json
python scripts/loadtest.py --url http://127.0.0.1:8000 --requests 2000 --concurrency 20
```

## Final-report analyses (Demo 3)

Each writes aggregate results to `data/processed/results/` and figures to `results/figures/`.
Every published count is 11 or more (PhysioNet small-cell rule).

```bash
python -m thyroid_cds.validate    # temporal validation, MIMIC-III -> MIMIC-IV 2013+   -> external_validation.json
python -m thyroid_cds.subgroups   # deployed model by sex, with bootstrap CIs          -> subgroups_sex.json
python -m thyroid_cds.monitor     # personalized TSH recheck interval (Cox, frontier)  -> monitoring.json
python -m thyroid_cds.effect      # raise vs. hold dose, target trial emulation (AIPW) -> treatment_effect.json
python scripts/plot_loadtest.py   # latency chart from loadtest.json                   -> figures/api_latency.png
```

### Live demo

```bash
scripts/demo.sh    # starts the API on :8000, sends the demo patient and an invalid request, then stops it
```
