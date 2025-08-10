"""
Module de diagnostic GPU pour projets de computer vision.

Ce module fournit des outils de diagnostic complets pour valider
l'installation CUDA et identifier les problèmes de configuration.
Il est conçu pour être réutilisable dans différents projets.
"""

import sys
import subprocess
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
from datetime import datetime


class CUDADiagnostics:
    """
    Classe principale pour diagnostiquer l'environnement CUDA.

    Cette classe encapsule toute la logique de diagnostic,
    rendant le code modulaire et testable.
    """

    def __init__(self, verbose: bool = True):
        """
        Initialise le système de diagnostic.

        Args:
            verbose: Active l'affichage détaillé des résultats
        """
        self.verbose = verbose
        self.results = {}
        self.recommendations = []

    def run_system_command(
        self, command: str, description: str
    ) -> Tuple[bool, str, str]:
        """
        Exécute une commande système de manière sécurisée.

        Cette méthode centralise l'exécution des commandes système
        avec gestion d'erreurs robuste et timeout de sécurité.

        Args:
            command: Commande à exécuter
            description: Description pour les logs

        Returns:
            Tuple (success, stdout, stderr)
        """
        if self.verbose:
            print(f"\n🔍 {description}")
            print("-" * 50)

        try:
            result = subprocess.run(
                command, shell=True, capture_output=True, text=True, timeout=30
            )

            success = result.returncode == 0

            if self.verbose:
                if success:
                    print(f"✅ Succès:")
                    print(result.stdout.strip())
                else:
                    print(f"❌ Erreur (code {result.returncode}):")
                    print(result.stderr.strip())

            return success, result.stdout, result.stderr

        except subprocess.TimeoutExpired:
            error_msg = "⏰ Timeout - commande trop longue"
            if self.verbose:
                print(error_msg)
            return False, "", error_msg
        except Exception as e:
            error_msg = f"💥 Exception: {str(e)}"
            if self.verbose:
                print(error_msg)
            return False, "", error_msg

    def diagnose_nvidia_driver(self) -> Dict:
        """
        Diagnostique l'installation du driver NVIDIA.

        Returns:
            Dictionnaire avec les résultats du diagnostic driver
        """
        if self.verbose:
            print("🎮 ÉTAPE 1: Vérification du Driver NVIDIA")
            print("=" * 60)

        # Test nvidia-smi
        success, stdout, stderr = self.run_system_command(
            "nvidia-smi", "Test nvidia-smi (driver status)"
        )

        driver_info = {
            "nvidia_smi_available": success,
            "driver_version": None,
            "cuda_version": None,
            "gpu_name": None,
            "gpu_memory": None,
        }

        if success:
            # Extraction des informations du driver depuis nvidia-smi
            lines = stdout.split("\n")
            for line in lines:
                if "Driver Version:" in line:
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == "Version:" and i + 1 < len(parts):
                            driver_info["driver_version"] = parts[i + 1]
                        elif (
                            part == "CUDA"
                            and i + 2 < len(parts)
                            and parts[i + 1] == "Version:"
                        ):
                            driver_info["cuda_version"] = parts[i + 2]
                elif "GeForce" in line or "Quadro" in line or "Tesla" in line:
                    # Extraction du nom du GPU
                    parts = line.split()
                    gpu_start = -1
                    for i, part in enumerate(parts):
                        if part in ["GeForce", "Quadro", "Tesla"]:
                            gpu_start = i
                            break
                    if gpu_start != -1:
                        gpu_parts = []
                        for i in range(gpu_start, len(parts)):
                            if "WDDM" in parts[i] or "|" in parts[i]:
                                break
                            gpu_parts.append(parts[i])
                        driver_info["gpu_name"] = " ".join(gpu_parts)

        self.results["driver"] = driver_info
        return driver_info

    def diagnose_cuda_toolkit(self) -> Dict:
        """
        Diagnostique l'installation du CUDA Toolkit.

        Returns:
            Dictionnaire avec les résultats du diagnostic CUDA
        """
        if self.verbose:
            print("\n🛠️ ÉTAPE 2: Vérification CUDA Toolkit")
            print("=" * 60)

        # Test nvcc
        nvcc_success, nvcc_stdout, nvcc_stderr = self.run_system_command(
            "nvcc --version", "Test nvcc (CUDA compiler)"
        )

        # Vérification des variables d'environnement
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")

        if self.verbose:
            if cuda_home:
                print(f"✅ CUDA_HOME détecté: {cuda_home}")
            else:
                print("⚠️ Variable CUDA_HOME non définie")

        # Recherche des installations CUDA
        cuda_installations = self._find_cuda_installations()

        cuda_info = {
            "nvcc_available": nvcc_success,
            "cuda_home": cuda_home,
            "installations_found": cuda_installations,
            "nvcc_version": None,
        }

        if nvcc_success:
            # Extraction de la version CUDA depuis nvcc
            lines = nvcc_stdout.split("\n")
            for line in lines:
                if "release" in line.lower():
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part.lower() == "release" and i + 1 < len(parts):
                            cuda_info["nvcc_version"] = parts[i + 1].rstrip(",")

        self.results["cuda_toolkit"] = cuda_info
        return cuda_info

    def _find_cuda_installations(self) -> List[str]:
        """
        Recherche les installations CUDA sur le système.

        Returns:
            Liste des chemins d'installation CUDA trouvés
        """
        common_cuda_paths = [
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA",
            "C:\\Program Files (x86)\\NVIDIA GPU Computing Toolkit\\CUDA",
        ]

        installations = []

        for base_path in common_cuda_paths:
            if Path(base_path).exists():
                if self.verbose:
                    print(f"📁 Répertoire CUDA trouvé: {base_path}")

                for version_dir in Path(base_path).iterdir():
                    if version_dir.is_dir() and version_dir.name.startswith("v"):
                        version_path = str(version_dir)
                        installations.append(version_path)
                        if self.verbose:
                            print(f"   Version disponible: {version_dir.name}")

        return installations

    def diagnose_python_environment(self) -> Dict:
        """
        Analyse l'environnement Python et les packages ML.

        Returns:
            Dictionnaire avec les informations sur l'environnement Python
        """
        if self.verbose:
            print("\n🐍 ÉTAPE 3: Analyse Environnement Python")
            print("=" * 60)
            print(f"Python version: {sys.version}")
            print(f"Python executable: {sys.executable}")

        packages_info = {}
        critical_packages = [
            "torch",
            "torchvision",
            "numpy",
            "ultralytics",
            "opencv-python",
        ]

        for package in critical_packages:
            try:
                module = __import__(
                    package.replace("-", "_")
                )  # opencv-python -> opencv_python
                version = getattr(module, "__version__", "Version inconnue")
                packages_info[package] = {"installed": True, "version": version}

                if self.verbose:
                    print(f"✅ {package}: {version}")

                # Informations spéciales pour PyTorch
                if package == "torch":
                    try:
                        packages_info[package].update(
                            {
                                "cuda_compiled": getattr(module.version, "cuda", None),
                                "cuda_available": (
                                    module.cuda.is_available()
                                    if hasattr(module, "cuda")
                                    else False
                                ),
                            }
                        )

                        if self.verbose:
                            print(f"   PyTorch build info:")
                            print(
                                f"   - CUDA compiled: {packages_info[package]['cuda_compiled']}"
                            )
                            print(
                                f"   - CUDA available: {packages_info[package]['cuda_available']}"
                            )
                    except Exception:
                        if self.verbose:
                            print("   - Informations build non disponibles")

            except ImportError:
                packages_info[package] = {"installed": False, "version": None}
                if self.verbose:
                    print(f"❌ {package}: Non installé")

        env_info = {
            "python_version": sys.version,
            "python_executable": sys.executable,
            "packages": packages_info,
        }

        self.results["python_environment"] = env_info
        return env_info

    def diagnose_pytorch_cuda(self) -> Dict:
        """
        Teste spécifiquement la compatibilité PyTorch/CUDA.

        Returns:
            Dictionnaire avec les résultats du test PyTorch/CUDA
        """
        if self.verbose:
            print("\n🔗 ÉTAPE 4: Test Compatibilité PyTorch/CUDA")
            print("=" * 60)

        pytorch_info = {
            "pytorch_installed": False,
            "pytorch_version": None,
            "cuda_available": False,
            "gpu_count": 0,
            "gpu_names": [],
        }

        try:
            import torch

            pytorch_info.update(
                {
                    "pytorch_installed": True,
                    "pytorch_version": torch.__version__,
                    "cuda_compiled": getattr(torch.version, "cuda", None),
                    "cuda_available": torch.cuda.is_available(),
                }
            )

            if self.verbose:
                print(f"PyTorch version: {torch.__version__}")
                print(f"CUDA compiled into PyTorch: {pytorch_info['cuda_compiled']}")
                print(f"CUDA available: {pytorch_info['cuda_available']}")

            if torch.cuda.is_available():
                pytorch_info["gpu_count"] = torch.cuda.device_count()

                for i in range(torch.cuda.device_count()):
                    gpu_name = torch.cuda.get_device_name(i)
                    pytorch_info["gpu_names"].append(gpu_name)
                    if self.verbose:
                        print(f"GPU {i}: {gpu_name}")
            else:
                if self.verbose:
                    print("🔍 Diagnostic des causes possibles:")
                    self._diagnose_cuda_issues(torch)

        except ImportError:
            if self.verbose:
                print("❌ PyTorch non installé - installation requise")

        self.results["pytorch_cuda"] = pytorch_info
        return pytorch_info

    def _diagnose_cuda_issues(self, torch_module):
        """
        Diagnostique les problèmes CUDA spécifiques à PyTorch.

        Args:
            torch_module: Module torch importé
        """
        try:
            torch_module.cuda.init()
            if self.verbose:
                print("   - Initialisation CUDA: ✅")
        except Exception as e:
            if self.verbose:
                print(f"   - Initialisation CUDA: ❌ {str(e)}")

        # Test des DLLs CUDA communes
        if self.verbose:
            print("   - Recherche des DLLs CUDA...")

        cuda_dlls = [
            "cudart64_110.dll",
            "cudart64_111.dll",
            "cudart64_112.dll",
            "cudart64_120.dll",
        ]
        for dll in cuda_dlls:
            try:
                import ctypes

                ctypes.CDLL(dll)
                if self.verbose:
                    print(f"     ✅ {dll} accessible")
            except:
                if self.verbose:
                    print(f"     ❌ {dll} non trouvée")

    def generate_recommendations(self) -> List[str]:
        """
        Génère des recommandations basées sur les résultats du diagnostic.

        Returns:
            Liste des recommandations de résolution
        """
        recommendations = []

        driver_ok = self.results.get("driver", {}).get("nvidia_smi_available", False)
        cuda_ok = self.results.get("cuda_toolkit", {}).get("nvcc_available", False)
        pytorch_cuda_ok = self.results.get("pytorch_cuda", {}).get(
            "cuda_available", False
        )

        if not driver_ok:
            recommendations.append(
                "Installez ou mettez à jour les drivers NVIDIA depuis GeForce Experience"
            )

        if driver_ok and not pytorch_cuda_ok:
            pytorch_version = (
                self.results.get("python_environment", {})
                .get("packages", {})
                .get("torch", {})
                .get("version", "")
            )
            if "+cpu" in pytorch_version:
                recommendations.append(
                    "Réinstallez PyTorch avec support CUDA: "
                    "pip uninstall torch torchvision && "
                    "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
                )
            elif not cuda_ok:
                recommendations.append(
                    "Installez CUDA Toolkit 11.8 ou 12.1 depuis le site NVIDIA"
                )

        if driver_ok and cuda_ok and not pytorch_cuda_ok:
            recommendations.append(
                "Vérifier la compatibilité entre la version PyTorch et CUDA Toolkit"
            )

        self.recommendations = recommendations
        return recommendations

    def run_complete_diagnosis(self) -> Dict:
        """
        Exécute un diagnostic complet et retourne tous les résultats.

        Returns:
            Dictionnaire complet avec tous les résultats de diagnostic
        """
        if self.verbose:
            print("🚀 DIAGNOSTIC CUDA COMPLET")
            print("=" * 60)
            print("Analyse systématique de la configuration CUDA/PyTorch")
            print()

        # Exécution de tous les diagnostics
        self.diagnose_nvidia_driver()
        self.diagnose_cuda_toolkit()
        self.diagnose_python_environment()
        self.diagnose_pytorch_cuda()

        # Génération des recommandations
        recommendations = self.generate_recommendations()

        # Résumé
        if self.verbose:
            self._display_summary()

        # Compilation des résultats finaux
        complete_results = {
            "timestamp": datetime.now().isoformat(),
            "diagnosis_results": self.results,
            "recommendations": recommendations,
            "overall_status": self._determine_overall_status(),
        }

        return complete_results

    def _display_summary(self):
        """Affiche un résumé visuel des résultats du diagnostic."""
        print("\n📋 RÉSUMÉ DU DIAGNOSTIC")
        print("=" * 60)

        driver_ok = self.results.get("driver", {}).get("nvidia_smi_available", False)
        cuda_ok = self.results.get("cuda_toolkit", {}).get("nvcc_available", False)
        pytorch_ok = self.results.get("pytorch_cuda", {}).get("cuda_available", False)

        print(f"Driver NVIDIA: {'✅' if driver_ok else '❌'}")
        print(f"CUDA Toolkit: {'✅' if cuda_ok else '❌'}")
        print(f"PyTorch CUDA: {'✅' if pytorch_ok else '❌'}")

        if self.recommendations:
            print("\n💡 RECOMMANDATIONS:")
            for i, rec in enumerate(self.recommendations, 1):
                print(f"{i}. {rec}")

    def _determine_overall_status(self) -> str:
        """
        Détermine le statut global du système.

        Returns:
            Statut global ('excellent', 'good', 'needs_attention', 'critical')
        """
        pytorch_cuda_ok = self.results.get("pytorch_cuda", {}).get(
            "cuda_available", False
        )
        driver_ok = self.results.get("driver", {}).get("nvidia_smi_available", False)

        if pytorch_cuda_ok:
            return "excellent"
        elif driver_ok:
            return "needs_attention"
        else:
            return "critical"

    def save_results(self, output_path: str) -> None:
        """
        Sauvegarde les résultats du diagnostic dans un fichier JSON.

        Args:
            output_path: Chemin du fichier de sortie
        """
        complete_results = {
            "timestamp": datetime.now().isoformat(),
            "diagnosis_results": self.results,
            "recommendations": self.recommendations,
            "overall_status": self._determine_overall_status(),
        }

        with open(output_path, "w") as f:
            json.dump(complete_results, f, indent=2)

        if self.verbose:
            print(f"📄 Diagnostic sauvegardé: {output_path}")


def main():
    """
    Point d'entrée principal pour l'exécution du diagnostic.

    Cette fonction peut être appelée directement ou importée
    comme module dans d'autres scripts.
    """
    diagnostics = CUDADiagnostics(verbose=True)
    results = diagnostics.run_complete_diagnosis()

    # Sauvegarde automatique des résultats
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"results/validation_reports/cuda_diagnosis_{timestamp}.json"

    # Création du répertoire si nécessaire
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    diagnostics.save_results(output_file)

    return results


if __name__ == "__main__":
    main()
