"""
LeafDoc - Agronomy Knowledge & Advisory Service
================================================
Gestionnaire d'accès et d'interrogation de la base de données agronomiques.
Associe chaque diagnostic (classe CNN) aux informations biologiques et aux préconisations
de traitement préventif, biologique et conventionnel.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, List


class AgronomyAdvisor:
    """Service de conseil agronomique basé sur le référentiel JSON."""

    def __init__(self, knowledge_base_path: str = "knowledge_base/diseases_data.json"):
        self.kb_path = Path(knowledge_base_path)
        self.data: Dict[str, Dict[str, Any]] = self._load_knowledge_base()

    def _load_knowledge_base(self) -> Dict[str, Dict[str, Any]]:
        """Charge le fichier JSON contenant les fiches agronomiques."""
        if not self.kb_path.exists():
            # Tentative de recherche relative depuis la racine du projet
            alt_path = Path(__file__).resolve().parent.parent.parent / "knowledge_base" / "diseases_data.json"
            if alt_path.exists():
                self.kb_path = alt_path
            else:
                raise FileNotFoundError(f"Base de connaissances introuvable : {self.kb_path}")

        with open(self.kb_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_advice(self, disease_code: str) -> Dict[str, Any]:
        """
        Récupère la fiche conseil complète pour un code de maladie donné.
        Ex: 'Tomato___Late_blight'
        """
        if disease_code in self.data:
            entry = self.data[disease_code].copy()
            entry["code"] = disease_code
            return entry

        # Fallback si le code n'est pas répertorié
        return {
            "code": disease_code,
            "culture": disease_code.split("___")[0] if "___" in disease_code else "Inconnue",
            "statut": "Indéterminé",
            "nom_francais": disease_code.replace("___", " - ").replace("_", " "),
            "nom_scientifique": "Non répertorié",
            "type_agent": "Inconnu",
            "gravite": "Inconnue",
            "symptomes": "Aucune description spécifique disponible pour cette classe.",
            "conditions_favorables": "Données environnementales non renseignées.",
            "traitements_preventifs": ["Isoler les plants suspects et demander l'avis d'un conseiller agronomique."],
            "traitements_biologiques": ["Surveillance accrue."],
            "traitements_conventionnels": ["Consulter la liste officielle des produits autorisés."]
        }

    def get_all_diseases(self) -> Dict[str, Dict[str, Any]]:
        """Retourne l'ensemble des fiches du référentiel."""
        return self.data

    def filter_by_crop(self, crop: str) -> List[Dict[str, Any]]:
        """Filtre les pathologies par espèce de plante (ex: 'Tomate', 'Pomme de terre', 'Vigne')."""
        results = []
        for code, details in self.data.items():
            if details.get("culture", "").lower() == crop.lower():
                item = details.copy()
                item["code"] = code
                results.append(item)
        return results

