"""
LeafDoc - Training & Evaluation Pipeline
=========================================
Script complet d'entraînement et d'évaluation du modèle :
1. Phase 1 : Entraînement de la tête de classification (Warmup, base gelée).
2. Phase 2 : Fine-Tuning des couches supérieures avec un faible taux d'apprentissage.
3. Évaluation rigoureuse sur le jeu de test indépendant.
4. Génération et sauvegarde de la matrice de confusion et du rapport de classification (F1-score, Recall).
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any

# Définir le répertoire local Keras pour éviter les conflits d'accès
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = str(Path(".keras").resolve())

try:
    import yaml
except ImportError:
    yaml = None
import numpy as np
import matplotlib.pyplot as plt

try:
    import seaborn as sns
except ImportError:
    sns = None

from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras

from src.data.data_loader import LeafDataLoader
from src.models.transfer_model import PlantDiseaseModelBuilder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | [%(levelname)s] | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("TrainPipeline")


def train_pipeline(config_path: str = "configs/config.yaml"):
    """Exécute l'intégralité du pipeline d'entraînement et d'évaluation."""
    target_path = Path(config_path)
    if target_path.suffix.lower() in ('.yaml', '.yml') and yaml is None:
        json_alt = target_path.with_suffix('.json')
        if json_alt.exists():
            target_path = json_alt

    if target_path.suffix.lower() == '.json' or yaml is None:
        with open(target_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        with open(target_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

    weights_dir = Path("models_weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = Path(config["model"]["save_path"])

    logger.info("1/5 - Chargement des datasets d'entraînement, validation et test...")
    loader = LeafDataLoader(config_path)
    train_ds, val_ds, test_ds = loader.get_datasets()
    class_meta = loader.load_class_indices()
    idx_to_class = {int(k): v for k, v in class_meta["idx_to_class"].items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    logger.info(f"Classes détectées ({len(class_names)}) : {class_names}")

    logger.info("2/5 - Construction de l'architecture CNN Transfer Learning...")
    builder = PlantDiseaseModelBuilder(config)
    model = builder.build_model()

    train_cfg = config["training"]
    warmup_epochs = train_cfg.get("warmup_epochs", 8)
    fine_tune_epochs = train_cfg.get("fine_tune_epochs", 12)
    warmup_lr = train_cfg.get("warmup_lr", 1e-3)
    fine_tune_lr = train_cfg.get("fine_tune_lr", 1e-5)

    # Copie immédiate de l'index des classes vers models_weights dès le début
    processed_indices = Path(config["dataset"]["processed_dir"]) / "class_indices.json"
    if processed_indices.exists():
        import shutil
        shutil.copy2(processed_indices, weights_dir / "class_indices.json")

    # -------------------------------------------------------------
    # PHASE 1 : WARMUP (Base gelée, entraînement de la tête)
    # -------------------------------------------------------------
    logger.info(f"--- DÉMARRAGE PHASE 1 : WARMUP ({warmup_epochs} époques, LR={warmup_lr}) ---")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=warmup_lr),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=str(model_save_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    callbacks_phase1 = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=train_cfg.get("early_stopping_patience", 4),
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=train_cfg.get("reduce_lr_factor", 0.5),
            patience=train_cfg.get("reduce_lr_patience", 2),
            min_lr=train_cfg.get("min_lr", 1e-6),
            verbose=1
        ),
        checkpoint_cb
    ]

    try:
        history_warmup = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=warmup_epochs,
            callbacks=callbacks_phase1
        )
        # Sauvegarde intermédiaire dès la fin de la Phase 1
        model.save(model_save_path)
        logger.info(f"Sauvegarde intermédiaire de Phase 1 réussie : {model_save_path}")
    except KeyboardInterrupt:
        logger.warning("\nEntraînement interrompu manuellement par l'utilisateur (Ctrl+C) durant Phase 1.")
        model.save(model_save_path)
        logger.info(f"Modèle partiel sauvegardé d'urgence dans : {model_save_path}")
        return

    # -------------------------------------------------------------
    # PHASE 2 : FINE-TUNING (Dégel partiel de la base convolutive)
    # -------------------------------------------------------------
    logger.info(f"--- DÉMARRAGE PHASE 2 : FINE-TUNING ({fine_tune_epochs} époques, LR={fine_tune_lr}) ---")
    fine_tune_at = train_cfg.get("fine_tune_at_layer", 100)
    builder.set_fine_tuning_state(unfreeze_from_layer=fine_tune_at)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=fine_tune_lr),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    callbacks_phase2 = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=train_cfg.get("early_stopping_patience", 4),
            restore_best_weights=True,
            verbose=1
        ),
        checkpoint_cb
    ]

    try:
        history_finetune = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks_phase2
        )
    except KeyboardInterrupt:
        logger.warning("\nEntraînement interrompu manuellement par l'utilisateur (Ctrl+C) durant Phase 2.")
        model.save(model_save_path)
        logger.info(f"Meilleur modèle sauvegardé d'urgence dans : {model_save_path}")
        return

    # Sauvegarde finale
    model.save(model_save_path)
    logger.info(f"Modèle optimal sauvegardé avec succès dans : {model_save_path}")

    # -------------------------------------------------------------
    # PHASE 3 : ÉVALUATION SUR LE JEU DE TEST & MÉTRIQUES
    # -------------------------------------------------------------
    logger.info("3/5 - Évaluation du modèle sur le jeu de test indépendant...")
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=-1))
        y_pred.extend(np.argmax(preds, axis=-1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    test_accuracy = float(np.mean(y_true == y_pred))
    logger.info(f"Accuracy sur l'ensemble de Test : {test_accuracy * 100:.2f}%")

    # Rapport F1-score / Recall / Precision
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )

    print("\n" + "=" * 80)
    print("RAPPORT DE CLASSIFICATION DÉTAILLÉ (JEU DE TEST)")
    print("=" * 80)
    print(report_text)
    print("=" * 80 + "\n")

    # Sauvegarde du rapport JSON
    with open(weights_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    # Matrice de confusion graphique
    logger.info("4/5 - Génération de la matrice de confusion...")
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(14, 11))

    if sns is not None:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax
        )
    else:
        # Fallback natif matplotlib si seaborn n'est pas installé
        cax = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(cax)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(class_names, fontsize=9)
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")

    ax.set_title(f"Matrice de Confusion - Test Set (Accuracy: {test_accuracy*100:.1f}%)", fontsize=14, pad=15)
    ax.set_xlabel("Classes Prédites", fontsize=12)
    ax.set_ylabel("Classes Réelles", fontsize=12)
    plt.tight_layout()

    cm_path = weights_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    logger.info(f"Matrice de confusion enregistrée dans : {cm_path}")

    # Copie de l'index des classes vers models_weights pour l'inférence en production
    processed_indices = Path(config["dataset"]["processed_dir"]) / "class_indices.json"
    if processed_indices.exists():
        import shutil
        shutil.copy2(processed_indices, weights_dir / "class_indices.json")

    logger.info("5/5 - Pipeline d'entraînement et d'évaluation terminé avec succès !")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Entraînement LeafDoc CNN")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Fichier de configuration.")
    args = parser.parse_args()
    train_pipeline(config_path=args.config)
