"""FastAPI prediction service for MP102 Housing Society Water Demand."""

import json
import logging
import sys
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
import yaml


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_data"):
            log_record.update(record.extra_data)
        return json.dumps(log_record)


logger = logging.getLogger("mp102_api")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logger.handlers = [handler]


def load_model(params_path: str = "params.yaml"):
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
    return joblib.load(params["artifacts"]["model_path"])


app = FastAPI(title="MP102 Water Demand API", version="1.0")
model = load_model()


class PredictRequest(BaseModel):
    flats_occupied: float = Field(..., ge=10, description="Flats occupied (must be >= 10)")
    temp_c: float
    garden_area_m2: float
    tank_level_morning_pct: float
    leak_complaints: int = Field(..., le=25, description="Open leak complaints (must be <= 25)")
    supply_hours: float
    supply_source: str
    tower: str


class PredictResponse(BaseModel):
    prediction: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    df = pd.DataFrame([req.model_dump()])
    pred = float(model.predict(df)[0])
    logger.info(
        "prediction_served",
        extra={"extra_data": {"tower": req.tower, "supply_source": req.supply_source, "prediction": round(pred, 2)}},
    )
    return PredictResponse(prediction=round(pred, 2))
