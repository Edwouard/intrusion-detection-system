#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script de validation système pour le projet de détection d'intrusion.

Ce script effectue une validation complète de la configuration du projet,
remplaçant l'ancienne validation par des pratiques de tests modernes.
"""

import sys
import subprocess
from pathlib import Path
from datetime import datetime
import io

# Configuration de l'encodage pour Windows
if sys.platform.startswith('win'):
    # Forcer UTF-8 pour Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


def run_command(command, description):
    """
    Exécute une commande et retourne le statut de succès et la sortie.
    
    Args:
        command: Commande à exécuter sous forme de liste
        description: Description pour les logs
    
    Returns:
        tuple: (succès: bool, sortie: str)
    """
    try:
        print(f"   Exécution : {description}...")
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent
        )
        return result.returncode == 0, result.stdout + result.stderr
    except Exception as e:
        return False, str(e)


def validate_project_structure():
    """Valide que le projet a une structure appropriée."""
    print("🔍 Test 1 : Validation de la structure du projet")
    print("-" * 50)
    
    project_root = Path(__file__).parent
    required_items = [
        ("validate_yolo.py", "Script de validation principal"),
        ("utils/", "Répertoire utils"),
        ("tests/", "Répertoire tests"),
        ("pyproject.toml", "Configuration du projet"),
        ("pytest.ini", "Configuration des tests")
    ]
    
    all_ok = True
    for item, description in required_items:
        path = project_root / item
        if path.exists():
            print(f"   ✅ {description}: {item}")
        else:
            print(f"   ❌ {description}: {item} (manquant)")
            all_ok = False
    
    return all_ok


def validate_python_syntax():
    """Valide la syntaxe Python des fichiers principaux."""
    print("\n🔍 Test 2 : Validation de la syntaxe Python")
    print("-" * 50)
    
    python_files = [
        "validate_yolo.py",
        "run_tests.py",
        "utils/gpu_diagnostics.py",
        "utils/model_manager.py",
        "utils/performance_benchmark.py"
    ]
    
    all_ok = True
    project_root = Path(__file__).parent
    
    for file_path in python_files:
        full_path = project_root / file_path
        if not full_path.exists():
            print(f"   ⚠️ {file_path} (introuvable, ignoré)")
            continue
            
        try:
            with open(full_path, 'r', encoding='utf-8') as f:
                content = f.read()
            compile(content, str(full_path), 'exec')
            print(f"   ✅ {file_path} (syntaxe correcte)")
        except SyntaxError as e:
            print(f"   ❌ {file_path} (erreur syntaxe : {e})")
            all_ok = False
        except Exception as e:
            print(f"   ⚠️ {file_path} (erreur lecture : {e})")
    
    return all_ok


def run_basic_tests():
    """Exécute les tests basiques qui ne nécessitent pas de dépendances."""
    print("\n🔍 Test 3 : Tests de fonctionnalité basique")
    print("-" * 50)
    
    # Utilise le lanceur de tests intégré pour les tests de base
    success, output = run_command(
        [sys.executable, "run_tests.py", "test_basic"],
        "Tests de fonctionnalité de base"
    )
    
    if success:
        print("   ✅ Tous les tests de base sont passés")
        return True
    else:
        print("   ❌ Certains tests de base ont échoué")
        # Afficher les dernières lignes de sortie pour le débogage
        lines = output.strip().split('\n')
        for line in lines[-5:]:
            print(f"      {line}")
        return False


def check_dependencies():
    """Vérifie les dépendances critiques."""
    print("\n🔍 Test 4 : Vérification des dépendances critiques")
    print("-" * 50)
    
    # Vérification de la version Python
    version = sys.version_info
    print(f"   Version Python : {version.major}.{version.minor}.{version.micro}")
    
    if version.major != 3 or version.minor < 9:
        print("   ❌ Python 3.9+ requis")
        return False
    else:
        print("   ✅ Version Python compatible")
    
    # Vérification de l'importation des modules de base (sans dépendances lourdes)
    critical_modules = [
        ("pathlib", "Opérations de chemin"),
        ("json", "Gestion JSON"),
        ("subprocess", "Exécution de processus"),
        ("datetime", "Opérations date/heure"),
    ]
    
    all_ok = True
    for module_name, description in critical_modules:
        try:
            __import__(module_name)
            print(f"   ✅ {description} ({module_name})")
        except ImportError:
            print(f"   ❌ {description} ({module_name}) - manquant")
            all_ok = False
    
    return all_ok


def check_optional_dependencies():
    """Vérifie les dépendances optionnelles."""
    print("\n🔍 Test 5 : Vérification des dépendances optionnelles")  
    print("-" * 50)
    
    optional_modules = [
        ("torch", "PyTorch pour l'apprentissage profond"),
        ("cv2", "OpenCV pour la vision par ordinateur"),
        ("numpy", "Calcul numérique"),
        ("ultralytics", "Framework YOLOv8"),
        ("psutil", "Surveillance système"),
        ("pytest", "Framework de tests")
    ]
    
    available = 0
    total = len(optional_modules)
    
    for module_name, description in optional_modules:
        try:
            __import__(module_name)
            print(f"   ✅ {description} ({module_name})")
            available += 1
        except ImportError:
            print(f"   ⚠️ {description} ({module_name}) - non disponible")
    
    print(f"\n   📊 Dépendances optionnelles : {available}/{total} disponibles")
    
    if available >= total * 0.5:  # Au moins 50% disponible
        print("   ✅ Dépendances suffisantes pour le fonctionnement de base")
        return True
    else:
        print("   ⚠️ Fonctionnalités limitées en raison de dépendances manquantes")
        return False


def generate_validation_report():
    """Génère un rapport de validation complet."""
    print("\n📊 RAPPORT DE VALIDATION SYSTÈME")
    print("=" * 65)
    
    # Exécution de tous les tests de validation
    tests = [
        ("Structure du projet", validate_project_structure),
        ("Syntaxe Python", validate_python_syntax),
        ("Tests de base", run_basic_tests),
        ("Dépendances critiques", check_dependencies),
        ("Dépendances optionnelles", check_optional_dependencies)
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n💥 Erreur dans {test_name} : {e}")
            results[test_name] = False
    
    # Résumé
    print(f"\n📋 RÉSUMÉ DE VALIDATION")
    print("-" * 30)
    
    passed = sum(1 for result in results.values() if result)
    total = len(results)
    
    print(f"Tests réussis : {passed}/{total}")
    
    for test_name, result in results.items():
        status = "✅" if result else "❌"
        print(f"   {status} {test_name}")
    
    # Recommandations
    print(f"\n💡 RECOMMANDATIONS")
    print("-" * 20)
    
    if passed == total:
        print("🎉 EXCELLENT ! Système entièrement validé")
        print("✅ Prêt pour le développement et l'utilisation en production")
        print("🚀 Tous les composants fonctionnent correctement")
        
    elif passed >= total * 0.8:  # 80%+ de succès
        print("✅ BON ! Système principalement prêt")
        print("🔧 Problèmes mineurs détectés - voir les tests échoués ci-dessus")
        print("➡️ Résoudre les problèmes restants pour des performances optimales")
        
    else:
        print("⚠️ ATTENTION NÉCESSAIRE ! Plusieurs problèmes détectés")
        print("🔧 Résoudre les tests échoués avant de continuer")
        print("📋 Se concentrer d'abord sur les dépendances critiques")
    
    # Sauvegarde du rapport
    save_validation_report(results)
    
    return passed == total


def save_validation_report(results):
    """Sauvegarde le rapport de validation dans un fichier."""
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # S'assurer que le répertoire de résultats existe
        results_dir = Path(__file__).parent / "results" / "validation_reports"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        report_file = results_dir / f"system_validation_{timestamp}.json"
        
        import json
        report_data = {
            "timestamp": datetime.now().isoformat(),
            "validation_type": "system_validation",
            "results": results,
            "overall_success": all(results.values()),
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "platform": sys.platform
        }
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n📄 Rapport sauvegardé : {report_file}")
        
        # Nettoyer les anciens rapports
        try:
            from utils.report_manager import clean_old_reports
            clean_old_reports(results_dir, keep_latest_count=1)
        except ImportError:
            pass  # Module optionnel
        
    except Exception as e:
        print(f"\n⚠️ Impossible de sauvegarder le rapport : {e}")


def main():
    """Point d'entrée principal."""
    print("🚀 VALIDATION DU SYSTÈME DE DÉTECTION D'INTRUSION")
    print("=" * 65)
    print("Validation complète de la configuration et de l'installation du projet")
    print(f"Validation démarrée : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    success = generate_validation_report()
    
    print("\n" + "=" * 65)
    if success:
        print("🎊 VALIDATION TERMINÉE AVEC SUCCÈS !")
        print("Le système de détection d'intrusion est prêt à l'utilisation.")
        return True
    else:
        print("🔧 VALIDATION TERMINÉE AVEC DES PROBLÈMES")
        print("Résoudre les problèmes ci-dessus et relancer la validation.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)