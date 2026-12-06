from fastapi import APIRouter

from app.api.v1 import platform

router = APIRouter()
router.include_router(platform.router)
