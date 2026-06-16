from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import structlog

from star_backend.logging_conf import configure_logging
from star_backend.config import get_settings
from star_backend.services import run_forecast_service

logger = structlog.get_logger()

@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    settings = get_settings()
    logger.info(f"🚀 STAR API: {settings.app_name} active")
    yield
    logger.info("🛑 STAR API: Shutting down")

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/predict")
async def get_prediction(
    horizon: int = Query(default=26, description="Months to bridge from Dec 2023")
):
    """
    Returns a JSON list of predicted cases. 
    Use horizon=26 to reach February 2026.
    """
    try:
        data = run_forecast_service(horizon=horizon)
        return {
            "status": "success",
            "data": data
        }
    except Exception as e:
        logger.error("api_prediction_failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))