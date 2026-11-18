"""
LeafDoc - Prediction & Grad-CAM Route
======================================
"""

import io
from fastapi import APIRouter, Request, UploadFile, File, HTTPException, Query
from PIL import Image
from api.schemas import DiagnosisResponse

router = APIRouter(tags=["Diagnosis & Inference"])


@router.post("/predict", response_model=DiagnosisResponse, summary="Diagnostique une feuille de plante")
async def predict_leaf(
    request: Request,
    file: UploadFile = File(..., description="Photographie de la feuille (JPEG ou PNG)"),
    gradcam: bool = Query(True, description="Inclure l'explicabilité visuelle Grad-CAM")
):
    """
    Endpoint principal :
    1. Réception de l'image de feuille téléversée.
    2. Classification par le CNN MobileNetV2 / EfficientNet.
    3. Calcul de la carte d'activation Grad-CAM.
    4. Récupération des recommandations agronomiques adaptées.
    """
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle n'est pas encore chargé en mémoire. Entraînez le modèle et redémarrez l'API."
        )

    # Validation du type MIME
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier fourni doit être une image (JPEG, PNG).")

    try:
        image_bytes = await file.read()
        image_pil = Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image corrompue ou illisible : {str(e)}")

    try:
        result = predictor.predict(image_pil, generate_gradcam=gradcam)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur durant l'inférence : {str(e)}")

