from fastapi import APIRouter

from app.api.v1 import anomalies

router = APIRouter()
router.include_router(anomalies.router)
