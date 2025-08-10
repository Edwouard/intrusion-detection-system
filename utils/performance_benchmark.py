"""
Module de benchmarking de performance pour modèles YOLOv8.

Ce module fournit des outils complets pour mesurer et analyser
les performances des modèles de computer vision, particulièrement
optimisé pour les applications de détection d'intrusion temps réel.
"""

import time
import numpy as np
import torch
import psutil
from typing import Dict, List, Optional, Union, Any
from pathlib import Path
import json
from datetime import datetime
import gc


class PerformanceBenchmark:
    """
    Classe principale pour le benchmarking de performance des modèles YOLO.

    Cette classe encapsule toute la logique de mesure de performance,
    permettant des comparaisons rigoureuses entre différents modèles
    et configurations matérielles.

    La conception modulaire permet une réutilisation facile dans
    différents contextes, de la validation initiale aux tests
    de performance en production.
    """

    def __init__(self, precision_iterations: int = 50, warmup_iterations: int = 5):
        """
        Initialise le système de benchmarking avec des paramètres configurables.

        Le nombre d'itérations de préchauffage est crucial pour obtenir des
        mesures fiables, particulièrement avec les GPUs qui nécessitent
        plusieurs passes pour atteindre leurs performances optimales.

        Args:
            precision_iterations: Nombre d'itérations pour les mesures précises
            warmup_iterations: Nombre d'itérations de préchauffage
        """
        self.precision_iterations = precision_iterations
        self.warmup_iterations = warmup_iterations
        self.benchmark_history = (
            []
        )  # Historique des benchmarks pour analyse comparative

        # Configuration des paramètres de test standardisés
        self.standard_test_image_size = (640, 640, 3)
        self.confidence_threshold = 0.5
        self.iou_threshold = 0.45

    def benchmark_model(
        self,
        model,
        model_name: str,
        device: Optional[str] = None,
        iterations: Optional[int] = None,
        test_image_size: Optional[tuple] = None,
    ) -> Dict[str, Any]:
        """
        Effectue un benchmark complet d'un modèle YOLO.

        Cette méthode mesure rigoureusement les performances d'inférence
        en tenant compte des variations de performance et en appliquant
        des techniques statistiques pour obtenir des résultats fiables.

        Args:
            model: Instance du modèle YOLO à benchmarker
            model_name: Nom identifiant du modèle pour les rapports
            device: Device cible ('cpu', 'cuda', ou None pour auto-détection)
            iterations: Nombre d'itérations (utilise la configuration par défaut si None)
            test_image_size: Taille de l'image de test (utilise la taille standard si None)

        Returns:
            Dictionnaire complet avec toutes les métriques de performance
        """
        print(f"⚡ Benchmark {model_name} en cours...")

        # Configuration des paramètres avec valeurs par défaut intelligentes
        iterations = iterations or self.precision_iterations
        test_image_size = test_image_size or self.standard_test_image_size
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Préparation du modèle et de l'environnement de test
        original_device = (
            next(model.parameters()).device if hasattr(model, "parameters") else None
        )
        model.to(device)

        # Nettoyage de la mémoire avant le benchmark pour des mesures précises
        self._cleanup_memory()

        # Création de l'image de test standardisée
        test_image = self._create_test_image(test_image_size)

        # Phase de préchauffage pour stabiliser les performances
        print(f"   Préchauffage ({self.warmup_iterations} itérations)...")
        self._warmup_model(model, test_image, device)

        # Mesures de performance principales
        print(f"   Mesures de précision ({iterations} itérations)...")
        timing_results = self._measure_inference_timing(
            model, test_image, device, iterations
        )

        # Mesures de consommation mémoire
        memory_results = self._measure_memory_usage(model, test_image, device)

        # Mesures de stabilité (variabilité des performances)
        stability_results = self._analyze_performance_stability(
            timing_results["raw_times"]
        )

        # Compilation des résultats complets
        benchmark_result = {
            "model_name": model_name,
            "device": str(device),
            "test_configuration": {
                "image_size": test_image_size,
                "iterations": iterations,
                "warmup_iterations": self.warmup_iterations,
                "confidence_threshold": self.confidence_threshold,
                "iou_threshold": self.iou_threshold,
            },
            "timing_metrics": timing_results,
            "memory_metrics": memory_results,
            "stability_metrics": stability_results,
            "derived_metrics": self._calculate_derived_metrics(
                timing_results, memory_results
            ),
            "timestamp": datetime.now().isoformat(),
            "system_info": self._capture_system_state(),
        }

        # Stockage dans l'historique pour analyses comparatives futures
        self.benchmark_history.append(benchmark_result)

        # Affichage des résultats principaux
        self._display_benchmark_results(benchmark_result)

        # Restauration de l'état original du modèle
        if original_device is not None:
            model.to(original_device)

        return benchmark_result

    def _create_test_image(self, size: tuple) -> np.ndarray:
        """
        Crée une image de test standardisée pour garantir la reproductibilité.

        L'image générée contient des patterns pseudo-aléatoires mais déterministes
        qui simulent le contenu visuel réel tout en garantissant des résultats
        reproductibles entre les exécutions.

        Args:
            size: Tuple (height, width, channels) de l'image désirée

        Returns:
            Image de test sous forme de tableau NumPy
        """
        # Génération déterministe pour reproductibilité
        np.random.seed(42)  # Seed fixe pour cohérence entre les tests

        height, width, channels = size

        # Création d'une image avec patterns réalistes
        # Combinaison de bruit et de structures géométriques simples
        base_noise = np.random.randint(
            0, 255, (height, width, channels), dtype=np.uint8
        )

        # Ajout de quelques formes géométriques pour simuler des objets
        # Ceci donne au modèle quelque chose de plus réaliste à traiter
        center_x, center_y = width // 2, height // 2
        y, x = np.ogrid[:height, :width]

        # Cercle central pour simuler un objet potentiel
        circle_mask = (x - center_x) ** 2 + (y - center_y) ** 2 < (
            min(width, height) // 4
        ) ** 2
        base_noise[circle_mask] = [128, 128, 128]  # Gris pour le cercle

        return base_noise

    def _warmup_model(self, model, test_image: np.ndarray, device: str) -> None:
        """
        Effectue le préchauffage du modèle pour stabiliser les performances.

        Le préchauffage est particulièrement important pour les GPUs qui
        peuvent avoir des performances variables lors des premières inférences
        due à l'initialisation des kernels CUDA et à la montée en température.

        Args:
            model: Modèle à préchauffer
            test_image: Image de test pour le préchauffage
            device: Device sur lequel effectuer le préchauffage
        """
        for i in range(self.warmup_iterations):
            with (
                torch.no_grad()
            ):  # Désactive le calcul de gradients pour économiser la mémoire
                try:
                    results = model(test_image, device=device, verbose=False)
                    # Force la synchronisation GPU si nécessaire
                    if device == "cuda" and torch.cuda.is_available():
                        torch.cuda.synchronize()
                except Exception as e:
                    print(f"   ⚠️ Erreur lors du préchauffage itération {i+1}: {str(e)}")
                    continue

    def _measure_inference_timing(
        self, model, test_image: np.ndarray, device: str, iterations: int
    ) -> Dict[str, float]:
        """
        Mesure précise des temps d'inférence avec analyse statistique.

        Cette méthode utilise des techniques de mesure de haute précision
        et applique des analyses statistiques pour caractériser la
        distribution des temps d'inférence.

        Args:
            model: Modèle à mesurer
            test_image: Image de test
            device: Device de calcul
            iterations: Nombre d'itérations de mesure

        Returns:
            Dictionnaire avec toutes les métriques de timing
        """
        raw_times = []

        for i in range(iterations):
            # Nettoyage de la mémoire GPU avant chaque mesure pour cohérence
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Mesure de haute précision
            start_time = time.perf_counter()

            try:
                with torch.no_grad():
                    results = model(test_image, device=device, verbose=False)

                    # Synchronisation GPU obligatoire pour mesure précise
                    if device == "cuda" and torch.cuda.is_available():
                        torch.cuda.synchronize()

                end_time = time.perf_counter()
                inference_time = end_time - start_time
                raw_times.append(inference_time)

            except Exception as e:
                print(f"   ⚠️ Erreur mesure itération {i+1}: {str(e)}")
                continue

            # Affichage du progrès pour les benchmarks longs
            if (i + 1) % (iterations // 4) == 0:
                print(f"      Progression: {i + 1}/{iterations}")

        # Analyse statistique des temps mesurés
        if not raw_times:
            raise RuntimeError("Aucune mesure de timing valide obtenue")

        raw_times_array = np.array(raw_times)

        return {
            "raw_times": raw_times,
            "avg_time_seconds": float(np.mean(raw_times_array)),
            "avg_time_ms": float(np.mean(raw_times_array) * 1000),
            "min_time_ms": float(np.min(raw_times_array) * 1000),
            "max_time_ms": float(np.max(raw_times_array) * 1000),
            "std_time_ms": float(np.std(raw_times_array) * 1000),
            "median_time_ms": float(np.median(raw_times_array) * 1000),
            "avg_fps": float(1.0 / np.mean(raw_times_array)),
            "max_fps": float(1.0 / np.min(raw_times_array)),
            "min_fps": float(1.0 / np.max(raw_times_array)),
        }

    def _measure_memory_usage(
        self, model, test_image: np.ndarray, device: str
    ) -> Dict[str, float]:
        """
        Mesure la consommation mémoire du modèle pendant l'inférence.

        Cette mesure est importante pour comprendre l'impact mémoire
        du modèle et planifier le déploiement sur des ressources limitées.

        Args:
            model: Modèle à analyser
            test_image: Image de test
            device: Device de calcul

        Returns:
            Dictionnaire avec les métriques de mémoire
        """
        memory_metrics = {}

        # Mesure de la mémoire système (RAM)
        process = psutil.Process()
        memory_before_ram = process.memory_info().rss / 1024 / 1024  # MB

        # Mesure de la mémoire GPU si disponible
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()  # Nettoyage avant mesure
            memory_before_gpu = torch.cuda.memory_allocated() / 1024 / 1024  # MB

        # Exécution d'une inférence pour mesurer l'impact mémoire
        try:
            with torch.no_grad():
                results = model(test_image, device=device, verbose=False)
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize()
        except Exception as e:
            print(f"   ⚠️ Erreur lors de la mesure mémoire: {str(e)}")
            return {"error": str(e)}

        # Mesure de la mémoire après inférence
        memory_after_ram = process.memory_info().rss / 1024 / 1024  # MB
        memory_metrics["ram_usage_mb"] = memory_after_ram - memory_before_ram

        if device == "cuda" and torch.cuda.is_available():
            memory_after_gpu = torch.cuda.memory_allocated() / 1024 / 1024  # MB
            memory_metrics["gpu_memory_mb"] = memory_after_gpu - memory_before_gpu
            memory_metrics["gpu_memory_total_mb"] = (
                torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
            )
            memory_metrics["gpu_memory_utilization_percent"] = (
                memory_after_gpu / memory_metrics["gpu_memory_total_mb"]
            ) * 100
        else:
            memory_metrics["gpu_memory_mb"] = 0
            memory_metrics["gpu_memory_available"] = False

        return memory_metrics

    def _analyze_performance_stability(
        self, raw_times: List[float]
    ) -> Dict[str, float]:
        """
        Analyse la stabilité des performances pour détecter les variations.

        La stabilité des performances est cruciale pour les applications
        temps réel où les variations de latence peuvent affecter l'expérience utilisateur.

        Args:
            raw_times: Liste des temps d'inférence bruts

        Returns:
            Dictionnaire avec les métriques de stabilité
        """
        times_array = np.array(raw_times)
        mean_time = np.mean(times_array)

        # Calcul du coefficient de variation (stabilité relative)
        coefficient_variation = (np.std(times_array) / mean_time) * 100

        # Analyse des outliers (valeurs aberrantes)
        q1 = np.percentile(times_array, 25)
        q3 = np.percentile(times_array, 75)
        iqr = q3 - q1
        outlier_threshold_low = q1 - 1.5 * iqr
        outlier_threshold_high = q3 + 1.5 * iqr

        outliers = times_array[
            (times_array < outlier_threshold_low)
            | (times_array > outlier_threshold_high)
        ]
        outlier_percentage = (len(outliers) / len(times_array)) * 100

        return {
            "coefficient_variation_percent": float(coefficient_variation),
            "outlier_percentage": float(outlier_percentage),
            "is_stable": coefficient_variation < 10.0 and outlier_percentage < 5.0,
            "percentile_95_ms": float(np.percentile(times_array, 95) * 1000),
            "percentile_99_ms": float(np.percentile(times_array, 99) * 1000),
        }

    def _calculate_derived_metrics(
        self, timing_results: Dict, memory_results: Dict
    ) -> Dict[str, Any]:
        """
        Calcule des métriques dérivées utiles pour l'analyse de performance.

        Ces métriques combinent les mesures de base pour fournir des insights
        plus profonds sur les capacités et limitations du modèle.

        Args:
            timing_results: Résultats des mesures de timing
            memory_results: Résultats des mesures de mémoire

        Returns:
            Dictionnaire avec les métriques dérivées
        """
        derived = {}

        # Métriques de capacité temps réel
        avg_fps = timing_results.get("avg_fps", 0)
        derived["real_time_capable"] = (
            avg_fps >= 15
        )  # Seuil pour applications temps réel
        derived["high_performance"] = avg_fps >= 30  # Seuil pour haute performance

        # Estimation du nombre de flux simultanés possibles
        if avg_fps > 0:
            derived["simultaneous_streams_15fps"] = int(avg_fps / 15)
            derived["simultaneous_streams_30fps"] = int(avg_fps / 30)

        # Efficacité mémoire (FPS par MB de mémoire utilisée)
        total_memory = memory_results.get("ram_usage_mb", 0) + memory_results.get(
            "gpu_memory_mb", 0
        )
        if total_memory > 0 and avg_fps > 0:
            derived["fps_per_mb_memory"] = avg_fps / total_memory

        # Classification de performance
        if avg_fps >= 60:
            derived["performance_class"] = "excellent"
        elif avg_fps >= 30:
            derived["performance_class"] = "high"
        elif avg_fps >= 15:
            derived["performance_class"] = "adequate"
        else:
            derived["performance_class"] = "limited"

        return derived

    def _capture_system_state(self) -> Dict[str, Any]:
        """
        Capture l'état du système au moment du benchmark.

        Ces informations sont cruciales pour interpréter les résultats
        et reproduire les conditions de test.

        Returns:
            Dictionnaire avec l'état du système
        """
        system_info = {
            "cpu_usage_percent": psutil.cpu_percent(interval=1),
            "memory_usage_percent": psutil.virtual_memory().percent,
            "cpu_count": psutil.cpu_count(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
        }

        if torch.cuda.is_available():
            system_info.update(
                {
                    "gpu_available": True,
                    "gpu_name": torch.cuda.get_device_name(0),
                    "gpu_memory_total_mb": torch.cuda.get_device_properties(
                        0
                    ).total_memory
                    / 1024
                    / 1024,
                    "cuda_version": torch.version.cuda,
                }
            )
        else:
            system_info["gpu_available"] = False

        return system_info

    def _cleanup_memory(self) -> None:
        """
        Nettoie la mémoire pour garantir des mesures précises.

        Le nettoyage de la mémoire avant les benchmarks est important
        pour éviter que les mesures soient influencées par l'état
        précédent du système.
        """
        gc.collect()  # Nettoyage Python

        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # Nettoyage cache GPU
            torch.cuda.synchronize()  # Synchronisation GPU

    def _display_benchmark_results(self, result: Dict[str, Any]) -> None:
        """
        Affiche les résultats de benchmark de manière lisible.

        Args:
            result: Dictionnaire complet des résultats de benchmark
        """
        timing = result["timing_metrics"]
        memory = result["memory_metrics"]
        stability = result["stability_metrics"]
        derived = result["derived_metrics"]

        print(f"   📊 Résultats pour {result['model_name']}:")
        print(f"      • Temps moyen: {timing['avg_time_ms']:.1f}ms")
        print(f"      • FPS moyen: {timing['avg_fps']:.1f}")
        print(f"      • FPS maximum: {timing['max_fps']:.1f}")
        print(f"      • Mémoire RAM: {memory['ram_usage_mb']:.1f}MB")

        if memory.get("gpu_memory_available", False):
            print(f"      • Mémoire GPU: {memory['gpu_memory_mb']:.1f}MB")

        print(
            f"      • Stabilité: {'✅' if stability['is_stable'] else '⚠️'} (CV: {stability['coefficient_variation_percent']:.1f}%)"
        )
        print(f"      • Performance: {derived['performance_class'].title()}")

        if derived["real_time_capable"]:
            print(f"      ✅ Capable temps réel (≥15 FPS)")
        else:
            print(f"      ⚠️ Performance limitée pour temps réel")

    def compare_benchmarks(
        self, model_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Compare les résultats de plusieurs benchmarks.

        Cette méthode analyse l'historique des benchmarks pour identifier
        le modèle optimal selon différents critères de performance.

        Args:
            model_names: Liste des modèles à comparer (tous si None)

        Returns:
            Dictionnaire avec l'analyse comparative
        """
        if not self.benchmark_history:
            print("⚠️ Aucun benchmark disponible pour comparaison")
            return {}

        # Filtrage selon les modèles demandés
        benchmarks_to_compare = self.benchmark_history
        if model_names:
            benchmarks_to_compare = [
                b for b in self.benchmark_history if b["model_name"] in model_names
            ]

        if not benchmarks_to_compare:
            print("⚠️ Aucun benchmark correspondant trouvé")
            return {}

        # Tri par FPS pour identifier le plus rapide
        sorted_by_fps = sorted(
            benchmarks_to_compare,
            key=lambda x: x["timing_metrics"]["avg_fps"],
            reverse=True,
        )

        comparison_result = {
            "fastest_model": sorted_by_fps[0]["model_name"],
            "fastest_fps": sorted_by_fps[0]["timing_metrics"]["avg_fps"],
            "models_real_time_capable": [
                b["model_name"]
                for b in benchmarks_to_compare
                if b["derived_metrics"]["real_time_capable"]
            ],
            "comparison_table": [],
        }

        # Construction du tableau de comparaison
        for benchmark in sorted_by_fps:
            comparison_result["comparison_table"].append(
                {
                    "model": benchmark["model_name"],
                    "fps": benchmark["timing_metrics"]["avg_fps"],
                    "latency_ms": benchmark["timing_metrics"]["avg_time_ms"],
                    "memory_mb": benchmark["memory_metrics"]["ram_usage_mb"],
                    "performance_class": benchmark["derived_metrics"][
                        "performance_class"
                    ],
                    "real_time_capable": benchmark["derived_metrics"][
                        "real_time_capable"
                    ],
                }
            )

        return comparison_result

    def save_benchmark_report(self, output_path: Optional[str] = None) -> str:
        """
        Sauvegarde un rapport complet de tous les benchmarks.

        Args:
            output_path: Chemin de sauvegarde (généré automatiquement si None)

        Returns:
            Chemin du fichier sauvegardé
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"results/benchmarks/performance_report_{timestamp}.json"

        # Création du répertoire si nécessaire
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # Compilation du rapport complet
        report = {
            "report_metadata": {
                "generated_at": datetime.now().isoformat(),
                "total_benchmarks": len(self.benchmark_history),
                "benchmark_configuration": {
                    "precision_iterations": self.precision_iterations,
                    "warmup_iterations": self.warmup_iterations,
                    "standard_image_size": self.standard_test_image_size,
                },
            },
            "benchmark_results": self.benchmark_history,
            "comparative_analysis": self.compare_benchmarks(),
        }

        # Sauvegarde du rapport
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"📄 Rapport de benchmark sauvegardé: {output_path}")
        return output_path


# Fonction utilitaire pour faciliter l'usage du module
def quick_benchmark(model, model_name: str, iterations: int = 50) -> Dict[str, Any]:
    """
    Fonction de convenance pour effectuer rapidement un benchmark.

    Cette fonction simplifie l'usage du module pour les cas d'usage courants
    pour mesurer rapidement les performances d'un modèle.

    Args:
        model: Modèle YOLO à benchmarker
        model_name: Nom du modèle
        iterations: Nombre d'itérations de test

    Returns:
        Résultats de benchmark
    """
    benchmark = PerformanceBenchmark(precision_iterations=iterations)
    return benchmark.benchmark_model(model, model_name)
