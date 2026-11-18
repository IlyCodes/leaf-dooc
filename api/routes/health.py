"""
LeafDoc - Health Route
=======================
"""

from fastapi import APIRouter, Request
from api.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Vérifie l'état de l'API et du modèle")
async def health_check(request: Request):
    """Retourne l'état de santé du service et indique si les poids du CNN sont chargés."""
    predictor = getattr(request.app.state, "predictor", None)
    model_loaded = predictor is not None and getattr(predictor, "model", None) is not None
    classes_count = len(predictor.idx_to_class) if model_loaded else 0

    return HealthResponse(
        status="healthy",
        model_loaded=model_loaded,
        version="1.0.0",
        classes_count=classes_count
    )

