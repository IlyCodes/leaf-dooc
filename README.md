# LeafDoc - Détection et Classification des Maladies des Plantes
## Tomate | Pomme de Terre | Vigne

LeafDoc est une solution industrielle complète combinant **Deep Learning**, **FastAPI** et **Streamlit** pour diagnostiquer 17 pathologies foliaires sur 3 cultures stratégiques avec explicabilité visuelle (**Grad-CAM**) et recommandations agronomiques.

---

### 📂 Structure du Projet

```text
leaf_doc/
├── api/                      # Backend REST API (FastAPI)
│   ├── main.py               # Point d'entrée de l'API & middlewares
│   ├── schemas.py            # Modèles de validation Pydantic
│   └── routes/
│       ├── health.py         # Diagnostic du serveur et chargement modèle
│       ├── predict.py        # Prédiction + Grad-CAM
│       └── diseases.py       # Consultation du référentiel agronomique
├── app/                      # Frontend Client (Streamlit)
│   ├── app.py                # Dashboard interactif
│   └── config.py             # Configuration du client API
├── configs/
│   └── config.yaml           # Hyperparamètres centralisés
├── data/
│   ├── raw/                  # Archive brute ou dossiers sources
│   └── processed/            # Dataset nettoyé (train, val, test)
├── knowledge_base/
│   └── diseases_data.json    # Base agronomique des 17 classes
├── models_weights/           # Poids du modèle entraîné (.keras)
├── src/                      # Cœur métier et algorithmique
│   ├── data/
│   │   ├── dataset_builder.py# Téléchargement direct, filtrage 17 classes & split stratifié
│   │   └── data_loader.py    # Pipeline optimisé tf.data & Data Augmentation
│   ├── models/
│   │   ├── transfer_model.py # MobileNetV2 / EfficientNetB0 avec Keras 3
│   │   ├── train.py          # Entraînement en 2 phases (Warmup + Fine-Tuning)
│   │   └── predictor.py      # Moteur d'inférence
│   ├── explainability/
│   │   └── gradcam.py        # Moteur de cartes de chaleur Grad-CAM
│   └── knowledge/
│       └── agronomy_advisor.py # Service de restitution des conseils agronomiques
└── requirements.txt          # Dépendances verrouillées
```

---

### 🚀 Démarrage Rapide

#### 1. Installation des dépendances
```bash
pip install -r requirements.txt
```

#### 2. Préparation automatique du dataset (17 classes ciblées)
```bash
python -m src.data.dataset_builder --download
```

#### 3. Entraînement du modèle (Transfer Learning + Fine-Tuning)
```bash
python -m src.models.train
```

#### 4. Lancement du Backend REST FastAPI
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Documentation Swagger accessible sur : `http://localhost:8000/docs`

#### 5. Lancement de l'Application Client Streamlit
```bash
streamlit run app/app.py
```

