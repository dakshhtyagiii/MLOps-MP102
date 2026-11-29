# G042 — MP102: Housing Society Water Demand (Bhopal)

**Group ID:** G042  
**Problem ID:** MP102 — Housing Society Water Demand (Bhopal)  
**Faculty:** Dr. Amit Soni (Batch 92+89)

## Members

| Enrolment No. | Name |
|---|---|
| S24CSEU0847 | DakshTyagi |
| S24CSEU0497 | ShauryaNigam |
| S24CSEU2414 | PrakharGarg |

## Pipeline Overview

- `src/mp102/`: Data inspection, cleaning, training (MLflow), monitoring/retraining, and holdout prediction.
- `app/main.py`: FastAPI prediction service (`POST /predict`, `GET /health`) with JSON structured logging.
- `tests/`: Automated pytest suite (including `TestClient` API tests).
- `k8s/`: Kubernetes Deployment (`mp102-api`, 2 replicas) and Service (`mp102-svc`).
- `reports/findings.yaml`: Data quality findings, MLflow tracking metadata, and drift/retraining results.
- `predictions/holdout_predictions.csv`: Final `@champion` predictions on `holdout_features.csv`.
