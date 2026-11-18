"""
LeafDoc - Pydantic Request & Response Schemas
==============================================
Modèles de validation pour l'API REST FastAPI.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., example="healthy")
    model_loaded: bool = Field(..., example=True)
    version: str = Field(..., example="1.0.0")
    classes_count: int = Field(..., example=17)


class TopPrediction(BaseModel):
    rank: int = Field(..., example=1)
    class_code: str = Field(..., example="Tomato___Late_blight")
    confidence: float = Field(..., example=0.964)


class PredictionDetails(BaseModel):
    crop: str = Field(..., example="Tomato")
    disease_code: str = Field(..., example="Tomato___Late_blight")
    disease_name_fr: str = Field(..., example="Mildiou de la tomate")
    is_healthy: bool = Field(..., example=False)
    confidence: float = Field(..., example=0.964)
    top_3: List[TopPrediction]


class ExplainabilityDetails(BaseModel):
    gradcam_base64: Optional[str] = Field(None, description="Image Grad-CAM encodée en data:image/jpeg;base64")


class AgronomicAdviceDetails(BaseModel):
    culture: str
    statut: str
    nom_francais: str
    nom_scientifique: str
    type_agent: str
    gravite: str
    symptomes: str
    conditions_favorables: str
    traitements_preventifs: List[str]
    traitements_biologiques: List[str]
    traitements_conventionnels: List[str]


class DiagnosisResponse(BaseModel):
    success: bool = True
    prediction: PredictionDetails
    explainability: ExplainabilityDetails
    agronomic_advice: AgronomicAdviceDetails


class DiseaseCatalogResponse(BaseModel):
    total_diseases: int
    crops: List[str]
    diseases: Dict[str, AgronomicAdviceDetails]

