"""Internal inference service. Only the API handles accounts and persistence."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.models import aspects, local_model
from src.predict import predict_sentiment


@asynccontextmanager
async def lifespan(app):
    local_model._load_production()
    aspects._load()
    yield


app = FastAPI(lifespan=lifespan)


class Input(BaseModel):
    text: str = Field(max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: Input):
    return predict_sentiment(payload.text)
