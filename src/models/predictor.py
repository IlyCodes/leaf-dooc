"""
LeafDoc - Unified Inference Service (Model + Grad-CAM + Agronomy Advisor)
========================================================================
Service d'inférence combinant l'évaluation par CNN, le moteur d'explicabilité Grad-CAM
et le conseiller agronomique.
"""

import io
import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

# Définir le répertoire local Keras pour éviter les conflits d'accès
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = str(Path(".keras").resolve())

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras

from src.explainability.gradcam import GradCAMExplainer
from src.knowledge.agronomy_advisor import AgronomyAdvisor


class LeafPredictor:
    """Service d'inférence complet pour le diagnostic foliaire."""

    def __init__(
        self,
        model_path: str = "models_weights/leaf_disease_model.keras",
        class_indices_path: str = "models_weights/class_indices.json",
        knowledge_base_path: str = "knowledge_base/diseases_data.json"
    ):
        self.model_path = Path(model_path)
        self.class_indices_path = Path(class_indices_path)

        # 1. Chargement du modèle de classification
        if not self.model_path.exists():
            raise FileNotFoundError(f"Fichier modèle introuvable : {self.model_path}. Lancez train.py pour l'entraîner.")
        self.model = keras.models.load_model(self.model_path)

        # 2. Chargement du mapping d'index de classes
        if not self.class_indices_path.exists():
            raise FileNotFoundError(f"Mapping d'index introuvable : {self.class_indices_path}.")
        with open(self.class_indices_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            self.idx_to_class = {int(k): v for k, v in meta["idx_to_class"].items()}

        # 3. Initialisation Grad-CAM
        self.explainer = GradCAMExplainer(self.model)

        # 4. Initialisation du conseiller agronomique
        self.advisor = AgronomyAdvisor(knowledge_base_path)

    def predict(
        self,
        image_pil: Image.Image,
        generate_gradcam: bool = True
    ) -> Dict[str, Any]:
        """
        Exécute le pipeline d'inférence complet à partir d'une image PIL.
        """
        # Conversion RGB
        image_rgb = image_pil.convert("RGB")

        # Redimensionnement aux dimensions d'entrée du modèle (224, 224)
        img_resized = image_rgb.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        # Inférence
        raw_preds = self.model.predict(img_batch, verbose=0)[0]

        # Classe dominante
        pred_idx = int(np.argmax(raw_preds))
        confidence = float(raw_preds[pred_idx])
        pred_class_code = self.idx_to_class[pred_idx]

        # Top-3 prédictions
        top3_indices = np.argsort(raw_preds)[::-1][:3]
        top3 = [
            {
                "rank": rank + 1,
                "class_code": self.idx_to_class[idx],
                "confidence": float(raw_preds[idx])
            }
            for rank, idx in enumerate(top3_indices)
        ]

        # Extraction de la culture
        crop = pred_class_code.split("___")[0] if "___" in pred_class_code else "Inconnu"

        # Génération Grad-CAM
        gradcam_base64 = None
        if generate_gradcam:
            try:
                heatmap = self.explainer.generate_heatmap(img_batch, class_index=pred_idx)
                _, superimposed_pil = self.explainer.overlay_gradcam(image_rgb, heatmap)
                gradcam_base64 = self.explainer.image_to_base64(superimposed_pil)
            except Exception as e:
                print(f"[Grad-CAM Warning] Erreur de génération : {e}")

        # Récupération de la fiche conseil agronomique
        advice = self.advisor.get_advice(pred_class_code)

        return {
            "prediction": {
                "crop": crop,
                "disease_code": pred_class_code,
                "disease_name_fr": advice.get("nom_francais", pred_class_code),
                "is_healthy": advice.get("statut") == "Saine",
                "confidence": confidence,
                "top_3": top3
            },
            "explainability": {
                "gradcam_base64": gradcam_base64
            },
            "agronomic_advice": advice
        }

