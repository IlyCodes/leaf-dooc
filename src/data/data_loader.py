"""
LeafDoc - Data Loader & Augmentation Pipeline
=============================================
Pipeline haute performance tf.data pour le chargement, le prétraitement et la Data Augmentation
robuste des images foliaires (224x224) optimisé pour GPU/CPU.
"""

import os
import json
import logging
from pathlib import Path
from typing import Tuple, Dict, Any

# Définir le répertoire local Keras pour éviter les conflits d'accès
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = str(Path(".keras").resolve())

try:
    import yaml
except ImportError:
    yaml = None
import tensorflow as tf
from tensorflow import keras
from keras import layers

logger = logging.getLogger("DataLoader")


def create_augmentation_pipeline(config: Dict[str, Any]) -> keras.Sequential:
    """
    Construit un pipeline de Data Augmentation sous forme de modèle séquentiel Keras.
    Ces transformations ne s'appliquent qu'en mode entraînement (training=True).
    """
    aug_cfg = config.get("data_augmentation", {})

    augmentation_layers = [
        layers.RandomFlip("horizontal_and_vertical", name="random_flip"),
        layers.RandomRotation(
            factor=aug_cfg.get("rotation_factor", 0.15),
            fill_mode="reflect",
            name="random_rotation"
        ),
        layers.RandomZoom(
            height_factor=aug_cfg.get("zoom_height_factor", 0.15),
            width_factor=aug_cfg.get("zoom_width_factor", 0.15),
            fill_mode="reflect",
            name="random_zoom"
        ),
        layers.RandomBrightness(
            factor=aug_cfg.get("brightness_factor", 0.15),
            name="random_brightness"
        ),
        layers.RandomContrast(
            factor=aug_cfg.get("contrast_factor", 0.15),
            name="random_contrast"
        )
    ]

    return keras.Sequential(augmentation_layers, name="data_augmentation_pipeline")


class LeafDataLoader:
    """Gestionnaire de chargement des datasets Train, Val et Test via tf.data."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config_path = Path(config_path)
        if self.config_path.suffix.lower() in ('.yaml', '.yml') and yaml is None:
            json_alt = self.config_path.with_suffix('.json')
            if json_alt.exists():
                self.config_path = json_alt

        if self.config_path.suffix.lower() == '.json' or yaml is None:
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)
        else:
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f)

        self.processed_dir = Path(self.config["dataset"]["processed_dir"])
        self.img_size = tuple(self.config["dataset"]["image_size"])
        self.batch_size = self.config["training"]["batch_size"]
        self.seed = self.config["project"]["random_seed"]

        self.augmentation_model = create_augmentation_pipeline(self.config)

    def load_class_indices(self) -> Dict[str, Any]:
        """Charge le mapping des classes sauvegardé par dataset_builder.py."""
        indices_path = self.processed_dir / "class_indices.json"
        if not indices_path.exists():
            raise FileNotFoundError(f"Index des classes introuvable: {indices_path}. Exécutez d'abord dataset_builder.py.")
        with open(indices_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_datasets(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Génère les 3 flux tf.data optimisés :
        - train_ds : mélangé, augmenté et mis en mémoire tampon.
        - val_ds   : déterministe et mis en mémoire tampon.
        - test_ds  : déterministe sans mélange (pour calcul des métriques et Grad-CAM).
        """
        train_dir = self.processed_dir / "train"
        val_dir = self.processed_dir / "val"
        test_dir = self.processed_dir / "test"

        for p in (train_dir, val_dir, test_dir):
            if not p.exists():
                raise FileNotFoundError(f"Dossier introuvable : {p}. Lancez d'abord le dataset_builder.")

        AUTOTUNE = tf.data.AUTOTUNE

        # 1. Chargement brut depuis les répertoires
        train_ds = keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="categorical",
            image_size=self.img_size,
            batch_size=self.batch_size,
            shuffle=True,
            seed=self.seed
        )

        val_ds = keras.utils.image_dataset_from_directory(
            val_dir,
            labels="inferred",
            label_mode="categorical",
            image_size=self.img_size,
            batch_size=self.batch_size,
            shuffle=False
        )

        test_ds = keras.utils.image_dataset_from_directory(
            test_dir,
            labels="inferred",
            label_mode="categorical",
            image_size=self.img_size,
            batch_size=self.batch_size,
            shuffle=False
        )

        # 2. Application de la Data Augmentation sur le set d'entraînement
        aug_model = self.augmentation_model
        train_ds = train_ds.map(
            lambda x, y: (aug_model(x, training=True), y),
            num_parallel_calls=AUTOTUNE
        )

        # 3. Optimisation du pipeline (Cache & Prefetching)
        train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
        val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
        test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

        return train_ds, val_ds, test_ds


if __name__ == "__main__":
    loader = LeafDataLoader()
    try:
        train_ds, val_ds, test_ds = loader.get_datasets()
        print(f"Chargement réussi :")
        print(f"  - Train batches : {len(train_ds)}")
        print(f"  - Val batches   : {len(val_ds)}")
        print(f"  - Test batches  : {len(test_ds)}")
    except Exception as e:
        print(f"Information : {e}")
