"""
LeafDoc - Diseases Catalog Routes
==================================
"""

from typing import Dict, Any, Optional
from fastapi import APIRouter, Request, HTTPException, Query
from api.schemas import DiseaseCatalogResponse, AgronomicAdviceDetails
from src.knowledge.agronomy_advisor import AgronomyAdvisor

router = APIRouter(prefix="/diseases", tags=["Agronomic Knowledge Base"])


@router.get("", summary="Consulte la base de connaissances agronomiques")
async def get_all_diseases(request: Request, crop: Optional[str] = Query(None, description="Filtrer par culture (Tomate, Pomme de terre, Vigne)")):
    """Retourne l'ensemble des fiches conseils ou un sous-ensemble filtré par culture."""
    advisor: AgronomyAdvisor = getattr(request.app.state, "advisor", None)
    if advisor is None:
        advisor = AgronomyAdvisor()

    all_data = advisor.get_all_diseases()

    if crop:
        filtered = {k: v for k, v in all_data.items() if v.get("culture", "").lower() == crop.lower()}
        return {
            "total_diseases": len(filtered),
            "crop_filter": crop,
            "diseases": filtered
        }

    return {
        "total_diseases": len(all_data),
        "crops": ["Tomate", "Pomme de terre", "Vigne"],
        "diseases": all_data
    }


@router.get("/{disease_code}", summary="Consulte la fiche détaillée d'une maladie")
async def get_disease_by_code(disease_code: str, request: Request):
    """Retourne la fiche descriptive complète pour une classe spécifique."""
    advisor: AgronomyAdvisor = getattr(request.app.state, "advisor", None)
    if advisor is None:
        advisor = AgronomyAdvisor()

    advice = advisor.get_advice(disease_code)
    if advice.get("statut") == "Indéterminé":
        raise HTTPException(status_code=404, detail=f"Maladie '{disease_code}' introuvable.")
    return advice

