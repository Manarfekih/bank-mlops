import os
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

state = {}  


@asynccontextmanager
async def lifespan(app):
    path = os.getenv("MODEL_PATH", "api/model/model.joblib")
    state["model"] = joblib.load(path) if os.path.exists(path) else None
    yield


app = FastAPI(title="Bank term deposit API", lifespan=lifespan)


class Client(BaseModel):
    age: int = Field(ge=18, le=100)
    job: Literal["management", "blue-collar", "technician", "admin.", "services", "retired",
                 "self-employed", "entrepreneur", "unemployed", "housemaid", "student", "unknown"]
    marital: Literal["married", "single", "divorced"]
    education: Literal["primary", "secondary", "tertiary", "unknown"]
    default: Literal["yes", "no"]
    balance: int
    housing: Literal["yes", "no"]
    loan: Literal["yes", "no"]
    contact: Literal["cellular", "telephone", "unknown"]
    day: int = Field(ge=1, le=31)
    month: Literal["jan", "feb", "mar", "apr", "may", "jun",
                   "jul", "aug", "sep", "oct", "nov", "dec"]
    duration: int = Field(ge=0)
    campaign: int = Field(ge=1)
    pdays: int = Field(ge=-1)
    previous: int = Field(ge=0)
    poutcome: Literal["unknown", "failure", "other", "success"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state.get("model") is not None}


@app.post("/predict")
def predict(client: Client):
    model = state.get("model")
    if model is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="Model not loaded")
    row = pd.DataFrame([client.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    return {"probability": round(probability, 4), "subscribes": probability >= 0.5}
