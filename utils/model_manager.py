"""
Gestionnaire de modèles YOLO pour le projet de détection d'intrusion.

Ce module centralise la gestion des modèles YOLOv8 :
téléchargement, chargement, optimisation et organisation des fichiers.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Union
import shutil
from ultralytics import YOLO
import torch
from .device_manager import get_device


class YOLOModelManager:
    """
    Gestionnaire centralisé pour les modèles YOLO.

    Cette classe encapsule toute la logique de gestion des modèles,
    garantissant une organisation cohérente et des performances optimales.
    """

    def __init__(self, models_dir: str = "data/models"):
        """
        Initialise le gestionnaire de modèles.

        Args:
            models_dir: Répertoire de stockage des modèles
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Modèles YOLOv8 disponibles avec leurs caractéristiques
        self.available_models = {
            "yolov8n.pt": {
                "size": "nano",
                "parameters": "3.2M",
                "description": "Modèle le plus rapide, idéal pour edge computing",
                "recommended_use": "temps réel, ressources limitées",
            },
            "yolov8s.pt": {
                "size": "small",
                "parameters": "11.2M",
                "description": "Équilibre optimal vitesse/précision",
                "recommended_use": "applications générales",
            },
            "yolov8m.pt": {
                "size": "medium",
                "parameters": "25.9M",
                "description": "Précision élevée avec performances correctes",
                "recommended_use": "précision prioritaire",
            },
            "yolov8l.pt": {
                "size": "large",
                "parameters": "43.7M",
                "description": "Haute précision, ressources importantes",
                "recommended_use": "serveurs performants",
            },
            "yolov8x.pt": {
                "size": "extra-large",
                "parameters": "68.2M",
                "description": "Précision maximale",
                "recommended_use": "recherche et développement",
            },
        }

        self.loaded_models = {}  # Cache des modèles chargés

    def ensure_model_available(
        self, model_name: str, force_download: bool = False
    ) -> Path:
        """
        Garantit qu'un modèle est disponible localement.

        Cette méthode télécharge le modèle s'il n'existe pas localement
        ou si un téléchargement forcé est demandé.

        Args:
            model_name: Nom du modèle (ex: 'yolov8n.pt')
            force_download: Force le re-téléchargement

        Returns:
            Chemin vers le fichier modèle local
        """
        model_path = self.models_dir / model_name

        if not model_path.exists() or force_download:
            print(f"📥 Téléchargement de {model_name}...")

            # YOLO télécharge automatiquement dans le répertoire courant
            # Nous devons donc gérer le déplacement
            temp_model = YOLO(model_name)  # Ceci télécharge dans le répertoire courant

            # Déplacement vers le répertoire des modèles
            current_dir_model = Path(model_name)
            if current_dir_model.exists():
                shutil.move(str(current_dir_model), str(model_path))
                print(f"✅ {model_name} organisé dans {self.models_dir}")

        return model_path

    def load_model(self, model_name: str, device: Optional[str] = None) -> YOLO:
        """
        Charge un modèle YOLO avec optimisations.

        Cette méthode implémente un cache intelligent et
        des optimisations de performance automatiques.

        Args:
            model_name: Nom du modèle à charger
            device: Device cible ('cpu', 'cuda', None pour auto-détection)

        Returns:
            Instance YOLO chargée et optimisée
        """
        # Détermination automatique du device optimal
        if device is None:
            device = get_device(verbose=False)

        cache_key = f"{model_name}_{device}"

        # Vérification du cache
        if cache_key in self.loaded_models:
            return self.loaded_models[cache_key]

        # Assurance que le modèle est disponible
        model_path = self.ensure_model_available(model_name)

        # Chargement avec gestion d'erreurs
        try:
            model = YOLO(str(model_path))
            model.to(device)

            # Optimisations spécifiques au device
            if device == "cuda" and torch.cuda.is_available():
                # Optimisations GPU
                torch.backends.cudnn.benchmark = True
                if hasattr(torch.backends.cudnn, "allow_tf32"):
                    torch.backends.cudnn.allow_tf32 = True

            # Mise en cache
            self.loaded_models[cache_key] = model

            print(f"✅ Modèle {model_name} chargé sur {device}")
            return model

        except Exception as e:
            print(f"❌ Erreur lors du chargement de {model_name}: {str(e)}")
            raise

    def get_model_info(self, model_name: str) -> Dict:
        """
        Retourne les informations détaillées d'un modèle.

        Args:
            model_name: Nom du modèle

        Returns:
            Dictionnaire avec les informations du modèle
        """
        base_info = self.available_models.get(model_name, {})
        model_path = self.models_dir / model_name

        info = {
            **base_info,
            "model_name": model_name,
            "local_path": str(model_path),
            "available_locally": model_path.exists(),
            "file_size_mb": None,
        }

        if model_path.exists():
            info["file_size_mb"] = model_path.stat().st_size / (1024 * 1024)

        return info

    def list_available_models(self) -> List[Dict]:
        """
        Liste tous les modèles disponibles avec leurs informations.

        Returns:
            Liste des informations de tous les modèles
        """
        return [
            self.get_model_info(model_name)
            for model_name in self.available_models.keys()
        ]

    def list_local_models(self) -> List[str]:
        """
        Liste les modèles présents localement.

        Returns:
            Liste des noms de modèles disponibles localement
        """
        local_models = []
        for model_file in self.models_dir.glob("*.pt"):
            if model_file.name in self.available_models:
                local_models.append(model_file.name)
        return local_models

    def cleanup_old_models(self) -> None:
        """
        Nettoie les anciens modèles et fichiers temporaires.

        Cette méthode supprime les fichiers modèles orphelins
        et libère l'espace disque.
        """
        print("🧹 Nettoyage des modèles...")

        # Suppression des fichiers .pt dans le répertoire racine (mal placés)
        root_models = Path(".").glob("*.pt")
        for model_file in root_models:
            if model_file.name in self.available_models:
                target_path = self.models_dir / model_file.name
                if not target_path.exists():
                    shutil.move(str(model_file), str(target_path))
                    print(f"📁 Déplacé {model_file.name} vers {self.models_dir}")
                else:
                    model_file.unlink()
                    print(f"🗑️ Supprimé doublon {model_file.name}")

        # Nettoyage du cache des modèles chargés
        self.loaded_models.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_recommended_model(
        self, target_fps: int = 15, precision_priority: bool = False
    ) -> str:
        """
        Recommande un modèle basé sur les critères de performance.

        Args:
            target_fps: FPS cible souhaité
            precision_priority: True si la précision est prioritaire sur la vitesse

        Returns:
            Nom du modèle recommandé
        """
        if precision_priority:
            if target_fps >= 30:
                return "yolov8m.pt"
            elif target_fps >= 20:
                return "yolov8s.pt"
            else:
                return "yolov8n.pt"
        else:  # Vitesse prioritaire
            if target_fps >= 25:
                return "yolov8n.pt"
            elif target_fps >= 15:
                return "yolov8s.pt"
            else:
                return "yolov8m.pt"  # Si même les FPS bas sont difficiles, privilégier la précision
