"""
LeafDoc - Grad-CAM Visual Explainability Engine
================================================
Générateur de cartes d'activation de classe (Gradient-weighted Class Activation Mapping).
Permet de mettre en évidence les zones de la feuille sur lesquelles le CNN base son diagnostic
(lésions foliaires, nécroses, jaunissements) par rapport au fond.
"""

import io
import os
import base64
from pathlib import Path
from typing import Tuple, Optional

# Définir le répertoire local Keras pour éviter les conflits d'accès
if "KERAS_HOME" not in os.environ:
    os.environ["KERAS_HOME"] = str(Path(".keras").resolve())

import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras


class GradCAMExplainer:
    """Moteur d'explicabilité visuelle Grad-CAM pour modèles Keras."""

    def __init__(self, model: keras.Model, target_layer_name: Optional[str] = None):
        self.model = model
        self.target_layer_name = target_layer_name or self._auto_detect_target_conv_layer()

        # Construction du sous-modèle extracteur de cartes d'activation et de sorties
        self.grad_model = self._build_gradient_submodel()

    def _auto_detect_target_conv_layer(self) -> str:
        """Détecte automatiquement la dernière couche de convolution 4D dans le modèle ou sa base."""
        # Vérification si le modèle encapsule un backbone (ex: MobileNetV2)
        for layer in reversed(self.model.layers):
            if isinstance(layer, keras.Model):
                # Exploration récursive du sous-modèle
                for sub_layer in reversed(layer.layers):
                    if "conv" in sub_layer.name.lower() or "relu" in sub_layer.name.lower() or "activation" in sub_layer.name.lower():
                        if len(getattr(sub_layer, "output_shape", [])) == 4 or len(getattr(sub_layer, "output", []).shape) == 4:
                            return sub_layer.name
            if "conv" in layer.name.lower() or "relu" in layer.name.lower():
                return layer.name

        # Fallback standard pour MobileNetV2
        return "out_relu"

    def _build_gradient_submodel(self) -> keras.Model:
        """Crée un modèle Keras intermédiaire extrayant [dernière_carte_conv, prédictions_finales]."""
        # Recherche de la couche cible dans le modèle ou dans un éventuel backbone
        target_layer = None
        backbone_model = None

        for layer in self.model.layers:
            if layer.name == self.target_layer_name:
                target_layer = layer
                break
            if isinstance(layer, keras.Model):
                for sub_layer in layer.layers:
                    if sub_layer.name == self.target_layer_name:
                        target_layer = sub_layer
                        backbone_model = layer
                        break
            if target_layer is not None:
                break

        if target_layer is None:
            # Recherche de la dernière couche 4D de la base
            for layer in self.model.layers:
                if isinstance(layer, keras.Model):
                    backbone_model = layer
                    target_layer = layer.layers[-1]
                    break

        if backbone_model is not None and target_layer is not None:
            # Extraction depuis le backbone
            intermediate_backbone = keras.Model(
                inputs=backbone_model.inputs,
                outputs=[target_layer.output, backbone_model.output]
            )

            # Assemblage avec le modèle parent
            inputs = self.model.inputs
            # Reconstruction du passage dans le modèle
            x = inputs[0]
            # Prétraitement
            for layer in self.model.layers:
                if layer == backbone_model:
                    conv_outputs, backbone_feat = intermediate_backbone(x)
                    x = backbone_feat
                elif "input" not in layer.name.lower():
                    x = layer(x)

            return keras.Model(inputs=inputs, outputs=[conv_outputs, x])

        # Cas d'un modèle séquentiel/fonctionnel direct
        return keras.Model(
            inputs=self.model.inputs,
            outputs=[self.model.get_layer(self.target_layer_name).output, self.model.output]
        )

    def generate_heatmap(
        self,
        img_array: np.ndarray,
        class_index: Optional[int] = None,
        eps: float = 1e-8
    ) -> np.ndarray:
        """
        Calcule la matrice d'activation Grad-CAM pour une classe donnée.
        img_array : shape (1, H, W, 3) en float32 (valeurs 0-255).
        """
        img_tensor = tf.cast(img_array, tf.float32)

        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_tensor)
            tape.watch(conv_outputs)

            if class_index is None:
                class_index = tf.argmax(predictions[0])

            # Score de la classe ciblée
            loss = predictions[:, class_index]

        # 1. Gradient du score par rapport aux cartes d'activation de la dernière couche conv
        grads = tape.gradient(loss, conv_outputs)

        # 2. Importance moyenne des filtres (Global Average Pooling des gradients)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # 3. Combinaison linéaire pondérée des cartes d'activation
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # 4. Rectification ReLU (seules les caractéristiques ayant une influence positive nous intéressent)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + eps)
        return heatmap.numpy()

    def overlay_gradcam(
        self,
        original_image_pil: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.45,
        colormap: int = cv2.COLORMAP_JET
    ) -> Tuple[np.ndarray, Image.Image]:
        """
        Superpose la carte d'activation colorée sur l'image d'origine.
        """
        # Redimensionnement de la heatmap aux dimensions exactes de l'image d'origine
        orig_w, orig_h = original_image_pil.size
        heatmap_resized = cv2.resize(heatmap, (orig_w, orig_h))

        # Normalisation [0, 255]
        heatmap_uint8 = np.uint8(255 * heatmap_resized)

        # Application de la palette thermique
        color_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
        color_heatmap_rgb = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)

        # Conversion image d'origine en array RGB
        orig_array = np.array(original_image_pil.convert("RGB"))

        # Superposition transparente pondérée
        superimposed = np.uint8(alpha * color_heatmap_rgb + (1.0 - alpha) * orig_array)
        superimposed_pil = Image.fromarray(superimposed)

        return superimposed, superimposed_pil

    @staticmethod
    def image_to_base64(image_pil: Image.Image, format: str = "JPEG") -> str:
        """Convertit une image PIL en chaîne encodée en base64 pour transmission via API REST."""
        buffered = io.BytesIO()
        image_pil.save(buffered, format=format, quality=90)
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return f"data:image/{format.lower()};base64,{img_str}"

