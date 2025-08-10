# -*- coding: utf-8 -*-
"""
Script principal de validation YOLOv8.

Ce script utilise une architecture modulaire avec
separation des responsabilités et réutilisabilité du code.
"""

import sys
from pathlib import Path
import io

# Configuration de l'encodage pour Windows
if sys.platform.startswith('win'):
    # Forcer UTF-8 pour Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Ajout du répertoire src au path pour les imports
sys.path.append(str(Path(__file__).parent / "src"))
sys.path.append(str(Path(__file__).parent / "utils"))

from utils.gpu_diagnostics import CUDADiagnostics
from utils.model_manager import YOLOModelManager
from utils.performance_benchmark import PerformanceBenchmark
import torch
import cv2
import numpy as np
from datetime import datetime
import time


class YOLOValidator:
    """
    Classe principale pour la validation complète de l'environnement YOLOv8.

    Cette classe orchestre tous les tests et utilise les modules spécialisés
    pour chaque aspect de la validation.
    """

    def __init__(self):
        """Initialise le validateur avec tous ses composants."""
        self.model_manager = YOLOModelManager()
        self.diagnostics = CUDADiagnostics(verbose=True)
        self.benchmark = PerformanceBenchmark()

        # Configuration des répertoires de résultats
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)

        (self.results_dir / "detection_samples").mkdir(exist_ok=True)

    def run_complete_validation(self):
        """
        Exécute une validation complète de l'environnement YOLOv8.

        Cette méthode orchestre tous les tests dans l'ordre optimal
        et fournit un rapport complet des résultats.
        """
        print("🚀 Validation YOLOv8 - Phase 1")
        print("=" * 65)
        print(
            "Validation complète de l'environnement YOLOv8"
        )
        print("Durée estimée: 2-3 minutes")
        print()

        # Test 1: Diagnostic système complet
        print("🔍 Test 1: Diagnostic système CUDA/PyTorch")
        cuda_results = self.diagnostics.run_complete_diagnosis()

        if cuda_results["overall_status"] == "critical":
            print("\n❌ Diagnostic critique - arrêt de la validation")
            return False

        # Test 2: Gestion et organisation des modèles
        print("\n📦 Test 2: Gestion des modèles YOLOv8")
        self._test_model_management()

        # Test 3: Test d'accès webcam
        print("\n📷 Test 3: Validation de l'accès webcam")
        webcam_ok = self._test_webcam_access()

        # Test 4: Benchmarks de performance
        print("\n⚡ Test 4: Benchmarks de performance")
        benchmark_results = self._run_performance_benchmarks()

        # Test 5: Tests de détection fonctionnelle
        if webcam_ok:
            print("\n🎯 Test 5: Tests de détection fonctionnelle")
            detection_results = self._test_detection_functionality()
        else:
            print("\n⚠️ Test 5: Sauté (webcam non accessible)")
            detection_results = None

        # Test 6: Comparaison et recommandations
        print("\n📊 Test 6: Analyse comparative et recommandations")
        self._generate_comprehensive_analysis(benchmark_results, detection_results)

        # Sauvegarde du rapport final
        self._save_validation_report(cuda_results, benchmark_results, detection_results)

        print("\n🎉 Validation terminée avec succès!")
        print("📊 Consultez les rapports détaillés dans le répertoire 'results/'")
        print("✅ L'environnement YOLOv8 est prêt pour la Phase 2!")

        return True

    def _test_model_management(self):
        """Teste la gestion et l'organisation des modèles."""
        print("   Nettoyage et organisation des modèles...")
        self.model_manager.cleanup_old_models()

        print("   Modèles disponibles:")
        for model_info in self.model_manager.list_available_models():
            status = (
                "✅ Local"
                if model_info["available_locally"]
                else "📥 Téléchargement requis"
            )
            print(
                f"      • {model_info['model_name']} ({model_info['size']}) - {status}"
            )

    def _test_webcam_access(self):
        """Teste l'accès à la webcam."""
        camera_index = int(os.getenv("CAMERA_INDEX", 0))

        try:
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                print(f"   ❌ Impossible d'ouvrir la caméra {camera_index}")
                return False

            ret, frame = cap.read()
            if not ret:
                print(f"   ❌ Impossible de lire depuis la caméra {camera_index}")
                cap.release()
                return False

            height, width = frame.shape[:2]
            print(
                f"   ✅ Caméra {camera_index} accessible - Résolution: {width}x{height}"
            )

            # Sauvegarde d'un échantillon
            sample_path = self.results_dir / "detection_samples" / "webcam_sample.jpg"
            cv2.imwrite(str(sample_path), frame)

            cap.release()
            return True

        except Exception as e:
            print(f"   ❌ Erreur webcam: {str(e)}")
            return False

    def _run_performance_benchmarks(self):
        """Exécute les benchmarks de performance avec le module spécialisé."""
        models_to_test = ["yolov8n.pt", "yolov8s.pt"]
        benchmark_results = {}

        for model_name in models_to_test:
            print(f"\n   Benchmark {model_name}:")

            # Chargement du modèle via le gestionnaire
            model = self.model_manager.load_model(model_name)

            # Benchmark via le module spécialisé
            result = self.benchmark.benchmark_model(
                model,
                model_name,
                iterations=50,  # Nombre d'itérations configurable
            )

            benchmark_results[model_name] = result

        return benchmark_results

    def _test_detection_functionality(self):
        """Teste la fonctionnalité de détection."""
        webcam_sample = self.results_dir / "detection_samples" / "webcam_sample.jpg"

        if not webcam_sample.exists():
            print("   ⚠️ Échantillon webcam non disponible")
            return None

        detection_results = {}
        models_to_test = self.model_manager.list_local_models()

        for model_name in models_to_test:
            if model_name in ["yolov8n.pt", "yolov8s.pt"]:  # Limitation pour la démo
                print(f"\n   Test de détection avec {model_name}:")

                model = self.model_manager.load_model(model_name)

                # Chargement et traitement de l'image
                image = cv2.imread(str(webcam_sample))
                print(f"      📸 Image chargée: {image.shape}")

                # Détection avec mesure du temps
                start_time = time.time()
                results = model(image, verbose=False)
                detection_time = time.time() - start_time

                # Analyse des résultats
                detections = results[0]
                num_detections = (
                    len(detections.boxes) if detections.boxes is not None else 0
                )

                print(f"      🔍 Détections trouvées: {num_detections}")
                print(f"      ⏱️ Temps de traitement: {detection_time*1000:.1f}ms")

                # Sauvegarde de l'image annotée
                annotated_image = detections.plot()
                output_path = (
                    self.results_dir
                    / "detection_samples"
                    / f"{model_name}_detection.jpg"
                )
                cv2.imwrite(str(output_path), annotated_image)
                print(f"      💾 Image annotée sauvée: {output_path}")

                # Détail des détections
                if num_detections > 0:
                    print("      📋 Détail des détections:")
                    boxes = detections.boxes
                    for i, box in enumerate(boxes):
                        confidence = float(box.conf)
                        class_id = int(box.cls)
                        class_name = model.names[class_id]
                        print(
                            f"         {i+1}. {class_name} (confiance: {confidence:.2f})"
                        )

                detection_results[model_name] = {
                    "num_detections": num_detections,
                    "detection_time_ms": detection_time * 1000,
                    "output_path": str(output_path),
                }

        return detection_results

    def _generate_comprehensive_analysis(self, benchmark_results, detection_results):
        """Génère une analyse comparative complète."""
        print("\n   📈 Tableau comparatif de performance:")
        print("   " + "=" * 70)
        print(
            f"   {'Modèle':<12} {'FPS Moyen':<12} {'Temps (ms)':<12} {'Détections':<12}"
        )
        print("   " + "-" * 70)

        # Tri par performance FPS
        sorted_models = sorted(
            benchmark_results.items(),
            key=lambda x: x[1]["timing_metrics"]["avg_fps"],
            reverse=True,
        )

        for model_name, result in sorted_models:
            fps = result["timing_metrics"]["avg_fps"]
            time_ms = result["timing_metrics"]["avg_time_ms"]
            detections = "N/A"

            if detection_results and model_name in detection_results:
                detections = str(detection_results[model_name]["num_detections"])

            print(f"   {model_name:<12} {fps:<12.1f} {time_ms:<12.1f} {detections:<12}")

        print("   " + "=" * 70)

        # Recommandations automatiques
        best_model = sorted_models[0]
        print(f"\n   🏆 Modèle optimal: {best_model[0]}")

        if best_model[1]["timing_metrics"]["avg_fps"] >= 15:
            print("   ✅ Objectif 15+ FPS atteint!")
            print("      → Prêt pour le développement temps réel")
        else:
            print("   ⚠️ Performance limite pour temps réel")
            print("      → Considérez des optimisations supplémentaires")

    def _save_validation_report(
        self, cuda_results, benchmark_results, detection_results
    ):
        """Sauvegarde un rapport complet de validation."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        complete_report = {
            "timestamp": datetime.now().isoformat(),
            "validation_version": "v1.0",
            "system_diagnosis": cuda_results,
            "performance_benchmarks": benchmark_results,
            "detection_tests": detection_results,
            "recommendations": self._generate_final_recommendations(benchmark_results),
        }

        report_path = (
            self.results_dir
            / "validation_reports"
            / f"complete_validation_{timestamp}.json"
        )
        report_path.parent.mkdir(exist_ok=True)

        import json
        import numpy as np

        def convert_numpy_types(obj):
            """Convertit les types numpy en types Python natifs pour la sérialisation JSON."""
            if isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj

        # Conversion des types numpy avant sérialisation
        serializable_report = convert_numpy_types(complete_report)

        with open(report_path, "w") as f:
            json.dump(serializable_report, f, indent=2)

        print(f"\n   📄 Rapport complet sauvegardé: {report_path}")

    def _generate_final_recommendations(self, benchmark_results):
        """Génère les recommandations finales pour la suite du projet."""
        recommendations = []

        if not benchmark_results:
            return ["Relancer la validation après résolution des problèmes système"]

        best_fps = max(result["timing_metrics"]["avg_fps"] for result in benchmark_results.values())

        if best_fps >= 20:
            recommendations.extend(
                [
                    "✅ Performances excellentes - Prêt pour Phase 2 (FastAPI)",
                    "🚀 Considérez l'utilisation de yolov8s pour plus de précision",
                    "🎥 Possibilité de traiter plusieurs flux simultanément",
                ]
            )
        elif best_fps >= 15:
            recommendations.extend(
                [
                    "✅ Performances suffisantes pour temps réel",
                    "⚡ Prêt pour Phase 2 avec yolov8n",
                    "🔧 Optimisations GPU disponibles si nécessaire",
                ]
            )
        else:
            recommendations.extend(
                [
                    "⚠️ Optimisations requises avant Phase 2",
                    "🔧 Vérifiez la configuration GPU",
                    "📏 Considérez une résolution plus faible",
                ]
            )

        return recommendations


def main():
    """Point d'entrée principal du script de validation."""
    validator = YOLOValidator()
    success = validator.run_complete_validation()

    if success:
        print("\n🎯 PROCHAINES ÉTAPES:")
        print("1. Examinez les rapports détaillés dans 'results/'")
        print("2. Commitez cette version dans Git")
        print("3. Préparation pour la Phase 2: Architecture FastAPI")
    else:
        print("\n🔧 ACTIONS REQUISES:")
        print("1. Résolvez les problèmes identifiés")
        print("2. Relancez la validation")

    return success


if __name__ == "__main__":
    import os

    # Chargement des variables d'environnement
    from dotenv import load_dotenv

    load_dotenv()

    main()
