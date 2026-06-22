from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from app.bias import compute_bias_metrics

app = FastAPI(title="arch-intelligence")


class BiasAuditRequest(BaseModel):
    tenantId: str
    modelVersion: str
    predictions: list[dict]


@app.get("/health")
def health():
    return {"status": "ok", "service": "arch-intelligence"}


@app.post("/api/v1/bias/audit")
def bias_audit(req: BiasAuditRequest):
    metrics = compute_bias_metrics(req.predictions)
    return {
        "tenantId": req.tenantId,
        "modelVersion": req.modelVersion,
        "metrics": metrics,
        "thresholdBreached": metrics.get("demographicParityDelta", 0) > 0.15,
    }


@app.get("/api/v1/bias/thresholds")
def bias_thresholds():
    return {
        "demographicParityDelta": 0.15,
        "equalizedOddsDelta": 0.10,
        "monitoringIntervalHours": 24,
    }
