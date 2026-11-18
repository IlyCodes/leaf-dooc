"""
LeafDoc - Transfer Learning Architecture (MobileNetV2 / EfficientNet)
=====================================================================
Implémentation d'un CNN avec Transfer Learning pour la classification des 17 pathologies foliaires.
Intègre la couche de prétraitement native pour une inférence directe et la gestion du Fine-Tuning.
"""

import os
from pathlib import Path
from typing import Dict, Any, Tuple

# Définir le répertoire local Keras pour éviter les conflits d'accès
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = str(Path(".keras").resolve())

import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers


class PlantDiseaseModelBuilder:
    """Constructeur de modèle CNN basé sur le Transfer Learning."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.img_size = tuple(config["dataset"]["image_size"])
        self.num_classes = len(config["dataset"]["target_classes"])
        self.backbone_name = config["model"].get("backbone", "MobileNetV2")
        self.weights = config["model"].get("weights", "imagenet")
        self.dense_units = config["model"].get("dense_units", 256)
        self.dropout_rate = config["model"].get("dropout_rate", 0.3)
        self.l2_reg = config["model"].get("l2_reg", 0.0001)

        self.base_model: keras.Model = None
        self.model: keras.Model = None

    def build_model(self) -> keras.Model:
        """
        Construit l'architecture complète :
        Inputs (224x224x3) -> Prétraitement MobileNet -> Base CNN (ImageNet) -> Tête de classification Dense
        """
        input_shape = (*self.img_size, 3)
        inputs = keras.Input(shape=input_shape, name="input_leaf_image")

        # 1. Prétraitement d'entrée intégré dans le graphe
        # MobileNetV2 attend des pixels normalisés dans [-1, 1]
        if self.backbone_name.lower() == "mobilenetv2":
            x = keras.applications.mobilenet_v2.preprocess_input(inputs)
            self.base_model = keras.applications.MobileNetV2(
                input_shape=input_shape,
                include_top=False,
                weights=self.weights
            )
            self.base_model._name = "mobilenetv2_backbone"
        elif self.backbone_name.lower() == "efficientnetb0":
            x = keras.applications.efficientnet.preprocess_input(inputs)
            self.base_model = keras.applications.EfficientNetB0(
                input_shape=input_shape,
                include_top=False,
                weights=self.weights
            )
            self.base_model._name = "efficientnetb0_backbone"
        else:
            raise ValueError(f"Architecture non supportée: {self.backbone_name}")

        # Base pré-entraînée initialement gelée
        self.base_model.trainable = False

        # Passage dans la base convolutive
        feature_maps = self.base_model(x, training=False)

        # 2. Tête de classification personnalisée
        pooled = layers.GlobalAveragePooling2D(name="global_avg_pool")(feature_maps)
        norm = layers.BatchNormalization(name="batch_norm")(pooled)
        dense = layers.Dense(
            self.dense_units,
            activation="relu",
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name="dense_feature_extractor"
        )(norm)
        drop = layers.Dropout(self.dropout_rate, name="dropout_regularization")(dense)
        outputs = layers.Dense(
            self.num_classes,
            activation="softmax",
            name="disease_predictions"
        )(drop)

        self.model = keras.Model(inputs=inputs, outputs=outputs, name=f"LeafDoc_{self.backbone_name}")
        return self.model

    def set_fine_tuning_state(self, unfreeze_from_layer: int = 100):
        """
        Dégèle les dernières couches de la base convolutive pour la phase 2 d'adaptation fine.
        """
        if self.base_model is None:
            raise RuntimeError("Le modèle doit d'abord être construit.")

        self.base_model.trainable = True
        total_layers = len(self.base_model.layers)

        # Gèle toutes les couches avant l'indice 'unfreeze_from_layer'
        for i, layer in enumerate(self.base_model.layers):
            if i < unfreeze_from_layer:
                layer.trainable = False
            else:
                # Ne pas dégeler les BatchNormalization pour stabiliser les statistiques moyennes
                if isinstance(layer, layers.BatchNormalization):
                    layer.trainable = False
                else:
                    layer.trainable = True

        trainable_count = sum([layer.trainable for layer in self.base_model.layers])
        print(f"[Fine-Tuning] Base dégelée à partir de la couche {unfreeze_from_layer}/{total_layers}.")
        print(f"[Fine-Tuning] Couches entraînables dans la base : {trainable_count}/{total_layers}.")

    def get_last_conv_layer_name(self) -> str:
        """Retourne le nom de la dernière couche de convolution utile pour Grad-CAM."""
        if self.backbone_name.lower() == "mobilenetv2":
            # Dernière couche d'activation avant le pooling dans MobileNetV2
            return "out_relu"
        elif self.backbone_name.lower() == "efficientnetb0":
            return "top_activation"
        return "Conv_1"


if __name__ == "__main__":
    dummy_cfg = {
        "dataset": {"image_size": [224, 224], "target_classes": [f"class_{i}" for i in range(17)]},
        "model": {"backbone": "MobileNetV2", "weights": None, "dense_units": 256, "dropout_rate": 0.3}
    }
    builder = PlantDiseaseModelBuilder(dummy_cfg)
    m = builder.build_model()
    m.summary(show_trainable=True)

