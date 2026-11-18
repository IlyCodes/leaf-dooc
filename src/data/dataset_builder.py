"""
LeafDoc - Dataset Builder Module
================================
Ce script gère le cycle complet d'ingestion et de préparation des données :
1. Téléchargement direct automatisé de l'archive PlantVillage (sans clé API).
2. Détection alternative de fichiers locaux existants dans data/raw (mode fallback).
3. Filtrage sélectif et exclusif des 17 classes cibles (Tomate, Pomme de terre, Vigne).
4. Contrôle d'intégrité strict des images (suppression des fichiers corrompus/invalides).
5. Partitionnement stratifié reproductible (Train: 70%, Val: 15%, Test: 15%).
6. Génération de l'index des classes (class_indices.json) et rapport statistique d'audit.
"""

import os
import sys
import shutil
import zipfile
import urllib.request
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image

try:
    import yaml
except ImportError:
    yaml = None

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | [%(levelname)s] | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("DatasetBuilder")


class DatasetBuilder:
    """Gestionnaire de téléchargement, filtrage et partitionnement du dataset."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config_path = Path(config_path)
        self.config = self._load_config()

        self.raw_dir = Path(self.config["dataset"]["raw_dir"])
        self.processed_dir = Path(self.config["dataset"]["processed_dir"])
        self.target_classes = set(self.config["dataset"]["target_classes"])
        self.download_url = self.config["dataset"]["direct_download_url"]
        self.random_seed = self.config.get("project", {}).get("random_seed", 42)

        self.train_split = self.config["dataset"].get("train_split", 0.70)
        self.val_split = self.config["dataset"].get("val_split", 0.15)
        self.test_split = self.config["dataset"].get("test_split", 0.15)

    def _load_config(self) -> dict:
        """Charge le fichier de configuration (YAML ou JSON)."""
        # Si le fichier YAML est spécifié mais que pyyaml n'est pas installé, tenter config.json
        target_path = self.config_path
        if target_path.suffix.lower() in ('.yaml', '.yml') and yaml is None:
            json_alt = target_path.with_suffix('.json')
            if json_alt.exists():
                target_path = json_alt

        if not target_path.exists():
            # Chercher dans configs/config.json
            alt_json = Path("configs/config.json")
            if alt_json.exists():
                target_path = alt_json
            else:
                raise FileNotFoundError(f"Configuration introuvable: {self.config_path}")

        if target_path.suffix.lower() == '.json' or yaml is None:
            with open(target_path, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            with open(target_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)

    def download_dataset(self, zip_filename: str = "plantvillage_master.zip") -> Path:
        """Télécharge l'archive PlantVillage officielle directement via HTTP avec barre de progression."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        destination_zip = self.raw_dir / zip_filename

        if destination_zip.exists() and destination_zip.stat().st_size > 10_000_000:
            logger.info(f"Archive locale existante détectée: {destination_zip} ({destination_zip.stat().st_size / (1024*1024):.1f} Mo)")
            return destination_zip

        logger.info(f"Démarrage du téléchargement direct depuis : {self.download_url}")
        logger.info(f"Destination : {destination_zip}")

        # Hook pour afficher l'avancement
        def _reporthook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100.0, downloaded * 100 / total_size)
                mb_downloaded = downloaded / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                sys.stdout.write(f"\r  -> Progression : {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} Mo)")
            else:
                sys.stdout.write(f"\r  -> Téléchargé : {downloaded / (1024 * 1024):.1f} Mo")
            sys.stdout.flush()

        try:
            opener = urllib.request.build_opener()
            opener.addheaders = [('User-agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(self.download_url, destination_zip, reporthook=_reporthook)
            print()
            logger.info("Téléchargement de l'archive terminé avec succès.")
            return destination_zip
        except Exception as e:
            logger.error(f"Échec du téléchargement direct: {e}")
            if destination_zip.exists():
                destination_zip.unlink()
            raise

    def extract_target_classes_from_zip(self, zip_path: Path) -> Path:
        """Extrait uniquement les 17 classes ciblées pour économiser la mémoire et l'espace disque."""
        logger.info("Extraction sélective des classes ciblées depuis l'archive zip...")
        extracted_temp_dir = self.raw_dir / "extracted_target"
        extracted_temp_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, 'r') as archive:
            file_list = archive.namelist()
            matched_files = 0

            for member in file_list:
                # Filtrer uniquement les sous-dossiers colorés de Tomate, Pomme de terre et Vigne
                parts = Path(member).parts
                # Structure type: PlantVillage-Dataset-master/raw/color/<NomClasse>/<fichier.jpg>
                for target_cls in self.target_classes:
                    if target_cls in parts and member.lower().endswith(('.jpg', '.jpeg', '.png')):
                        # Répertoire de destination pour cette classe
                        cls_dir = extracted_temp_dir / target_cls
                        cls_dir.mkdir(parents=True, exist_ok=True)
                        dest_file = cls_dir / Path(member).name

                        # Extraction directe du flux binaire
                        with archive.open(member) as source, open(dest_file, "wb") as target:
                            shutil.copyfileobj(source, target)
                        matched_files += 1

            logger.info(f"Extraction terminée : {matched_files} images extraites pour les 17 classes.")

        return extracted_temp_dir

    def scan_local_raw_directory(self) -> Path:
        """Détecte si un dossier brut contenant les classes cibles existe déjà en local."""
        candidates = [
            self.raw_dir / "extracted_target",
            self.raw_dir / "PlantVillage",
            self.raw_dir / "color",
            self.raw_dir
        ]

        for cand in candidates:
            if cand.exists() and cand.is_dir():
                found_targets = [d.name for d in cand.iterdir() if d.is_dir() and d.name in self.target_classes]
                if len(found_targets) >= 3:  # Au moins plusieurs classes cibles trouvées
                    logger.info(f"Dossier source valide détecté : {cand} ({len(found_targets)}/{len(self.target_classes)} classes cibles)")
                    return cand

        return None

    def validate_image(self, file_path: Path) -> bool:
        """Vérifie l'intégrité d'une image avec PIL (anti-fichiers corrompus/vides)."""
        if file_path.stat().st_size == 0:
            return False
        try:
            with Image.open(file_path) as img:
                img.verify()
            # Deuxième vérification (chargement des pixels)
            with Image.open(file_path) as img:
                img.load()
                if img.mode not in ("RGB", "L", "RGBA"):
                    return False
            return True
        except Exception:
            return False

    def build_stratified_dataset(self, source_dir: Path) -> Dict[str, Dict[str, int]]:
        """Scinde les données en ensembles train / val / test stratifiés de manière déterministe."""
        import random
        random.seed(self.random_seed)

        logger.info(f"Création de la structure partitionnée dans : {self.processed_dir}")

        train_dir = self.processed_dir / "train"
        val_dir = self.processed_dir / "val"
        test_dir = self.processed_dir / "test"

        for split_dir in (train_dir, val_dir, test_dir):
            if split_dir.exists():
                shutil.rmtree(split_dir)
            split_dir.mkdir(parents=True, exist_ok=True)

        stats: Dict[str, Dict[str, int]] = {}
        class_list = sorted(list(self.target_classes))

        # Table de correspondance ordonnée classe <-> index
        class_indices = {cls_name: idx for idx, cls_name in enumerate(class_list)}
        classes_meta = {
            "num_classes": len(class_list),
            "class_to_idx": class_indices,
            "idx_to_class": {idx: cls_name for cls_name, idx in class_indices.items()}
        }

        with open(self.processed_dir / "class_indices.json", "w", encoding="utf-8") as f:
            json.dump(classes_meta, f, indent=2, ensure_ascii=False)

        # Création des sous-dossiers par classe
        for cls_name in class_list:
            (train_dir / cls_name).mkdir(parents=True, exist_ok=True)
            (val_dir / cls_name).mkdir(parents=True, exist_ok=True)
            (test_dir / cls_name).mkdir(parents=True, exist_ok=True)

            source_cls_dir = source_dir / cls_name
            if not source_cls_dir.exists():
                # Recherche insensible à la casse ou variante de tirets
                matches = [d for d in source_dir.iterdir() if d.is_dir() and d.name.lower() == cls_name.lower()]
                if matches:
                    source_cls_dir = matches[0]

            if not source_cls_dir.exists():
                logger.warning(f"Classe manquante dans la source : {cls_name}")
                stats[cls_name] = {"train": 0, "val": 0, "test": 0, "total": 0}
                continue

            # Récupération et validation des images
            valid_images = []
            for img_file in source_cls_dir.glob("*.*"):
                if img_file.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    if self.validate_image(img_file):
                        valid_images.append(img_file)

            # Mélange aléatoire fixé par seed
            random.shuffle(valid_images)
            total = len(valid_images)

            n_train = int(total * self.train_split)
            n_val = int(total * self.val_split)

            train_files = valid_images[:n_train]
            val_files = valid_images[n_train:n_train + n_val]
            test_files = valid_images[n_train + n_val:]

            # Copie dans les dossiers de destination
            for f in train_files:
                shutil.copy2(f, train_dir / cls_name / f.name)
            for f in val_files:
                shutil.copy2(f, val_dir / cls_name / f.name)
            for f in test_files:
                shutil.copy2(f, test_dir / cls_name / f.name)

            stats[cls_name] = {
                "train": len(train_files),
                "val": len(val_files),
                "test": len(test_files),
                "total": total
            }

        self._print_audit_report(stats)
        return stats

    def _print_audit_report(self, stats: Dict[str, Dict[str, int]]):
        """Affiche un tableau récapitulatif complet de la répartition des données."""
        print("\n" + "=" * 90)
        print(f"{'RAPPORT D AUDIT DU DATASET PARTITIONNÉ (17 CLASSES)':^90}")
        print("=" * 90)
        print(f"{'Nom de la Classe':<48} | {'Train':>8} | {'Val':>8} | {'Test':>8} | {'Total':>8}")
        print("-" * 90)

        tot_train = tot_val = tot_test = tot_all = 0
        for cls_name, counts in stats.items():
            print(f"{cls_name:<48} | {counts['train']:>8} | {counts['val']:>8} | {counts['test']:>8} | {counts['total']:>8}")
            tot_train += counts['train']
            tot_val += counts['val']
            tot_test += counts['test']
            tot_all += counts['total']

        print("-" * 90)
        print(f"{'TOTAL GLOBAL':<48} | {tot_train:>8} | {tot_val:>8} | {tot_test:>8} | {tot_all:>8}")
        if tot_all > 0:
            print(f"{'PROPORTIONS RÉELLES':<48} | {tot_train/tot_all*100:>7.1f}% | {tot_val/tot_all*100:>7.1f}% | {tot_test/tot_all*100:>7.1f}% | 100.0%")
        print("=" * 90 + "\n")

    def run(self, force_download: bool = False, local_source: str = None) -> Dict[str, Dict[str, int]]:
        """Point d'entrée du pipeline de préparation."""
        logger.info("=== DÉBUT DU PIPELINE DE PRÉPARATION DU DATASET ===")

        source_dir = None
        if local_source:
            source_path = Path(local_source)
            if source_path.exists():
                source_dir = source_path

        if not source_dir and not force_download:
            # Vérification locale préalable
            source_dir = self.scan_local_raw_directory()

        if not source_dir:
            # Téléchargement direct automatisé
            zip_path = self.download_dataset()
            source_dir = self.extract_target_classes_from_zip(zip_path)

        stats = self.build_stratified_dataset(source_dir)
        logger.info("=== PIPELINE DE PRÉPARATION TERMINÉ AVEC SUCCÈS ===")
        return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingestion et structuration du dataset LeafDoc.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Chemin du fichier de configuration.")
    parser.add_argument("--download", action="store_true", help="Force le téléchargement direct de l'archive.")
    parser.add_argument("--source", type=str, default=None, help="Chemin d'un dossier source local existant.")

    args = parser.parse_args()
    builder = DatasetBuilder(config_path=args.config)
    builder.run(force_download=args.download, local_source=args.source)
