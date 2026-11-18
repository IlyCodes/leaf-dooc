"""
LeafDoc - FastAPI Main Application
===================================
Point d'entrée du serveur REST API.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from api.routes import health, predict, diseases
from src.knowledge.agronomy_advisor import AgronomyAdvisor

logger = logging.getLogger("LeafDocAPI")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise le modèle de Deep Learning et la base de connaissances au démarrage."""
    logger.info("Chargement des services LeafDoc...")

    # Chargement du conseiller agronomique
    try:
        app.state.advisor = AgronomyAdvisor("knowledge_base/diseases_data.json")
        logger.info("Base agronomique chargée avec succès.")
    except Exception as e:
        logger.warning(f"Impossible de charger la base agronomique : {e}")
        app.state.advisor = None

    # Chargement du modèle de prédiction si disponible
    model_path = Path("models_weights/leaf_disease_model.keras")
    indices_path = Path("models_weights/class_indices.json")

    if model_path.exists() and indices_path.exists():
        try:
            from src.models.predictor import LeafPredictor
            app.state.predictor = LeafPredictor(
                model_path=str(model_path),
                class_indices_path=str(indices_path),
                knowledge_base_path="knowledge_base/diseases_data.json"
            )
            logger.info("Modèle CNN & Grad-CAM chargés avec succès en mémoire.")
        except Exception as e:
            logger.error(f"Échec du chargement du prédicteur : {e}")
            app.state.predictor = None
    else:
        logger.warning(f"Poids du modèle non trouvés à l'emplacement : {model_path}.")
        logger.warning("L'API démarrera en mode dégradé (seul l'endpoint /diseases sera pleinement actif).")
        app.state.predictor = None

    yield
    logger.info("Arrêt des services LeafDoc.")


app = FastAPI(
    title="LeafDoc - Diagnostic Foliaire API",
    description="API REST de classification des maladies foliaires (Tomate, Pomme de terre, Vigne) avec Grad-CAM et conseils agronomiques.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configuration CORS pour autoriser Streamlit et autres clients web/mobiles
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Enregistrement des routes avec préfixe de versioning /api/v1
app.include_router(health.router, prefix="/api/v1")
app.include_router(predict.router, prefix="/api/v1")
app.include_router(diseases.router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
async def root():
    """Redirection par défaut vers la documentation interactive Swagger."""
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)

