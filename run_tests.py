#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lanceur de tests simple pour le système de détection d'intrusion.

Ce script fournit un moyen facile d'exécuter les tests sans nécessiter l'installation de pytest.
Il peut exécuter des modules de tests individuels ou tous les tests.
"""

import sys
import unittest
from pathlib import Path
import importlib.util
import io

# Configuration de l'encodage pour Windows
if sys.platform.startswith('win'):
    # Forcer UTF-8 pour Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "utils"))


def discover_and_run_tests():
    """
    Découvre et exécute tous les tests dans le répertoire tests.
    
    Returns:
        bool: True si tous les tests ont réussi, False sinon
    """
    print("🔬 Exécution des tests du système de détection d'intrusion")
    print("=" * 50)
    
    tests_dir = project_root / "tests"
    if not tests_dir.exists():
        print("❌ Répertoire tests non trouvé !")
        return False
    
    # Discover all test files
    test_files = list(tests_dir.glob("test_*.py"))
    if not test_files:
        print("❌ Aucun fichier de test trouvé !")
        return False
    
    print(f"📁 {len(test_files)} modules de tests trouvés :")
    for test_file in test_files:
        print(f"   • {test_file.name}")
    
    print("\n🚀 Démarrage de l'exécution des tests...\n")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Load tests from each module
    for test_file in test_files:
        module_name = test_file.stem
        spec = importlib.util.spec_from_file_location(module_name, test_file)
        
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Add module tests to suite
            module_suite = loader.loadTestsFromModule(module)
            suite.addTests(module_suite)
            
        except Exception as e:
            print(f"⚠️ Failed to load {test_file.name}: {e}")
            continue
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 50)
    print("📊 RÉSUMÉ DES TESTS")
    print("=" * 50)
    
    total_tests = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    passed = total_tests - failures - errors
    
    print(f"Total des tests: {total_tests}")
    print(f"Réussis: {passed} ✅")
    print(f"Échoués: {failures} ❌")
    print(f"Erreurs: {errors} 💥")
    
    if result.failures:
        print(f"\n❌ ÉCHECS:")
        for test, traceback in result.failures:
            print(f"   • {test}: {traceback.split('AssertionError:')[-1].strip()}")
    
    if result.errors:
        print(f"\n💥 ERREURS:")
        for test, traceback in result.errors:
            print(f"   • {test}: {traceback.split('Exception:')[-1].strip()}")
    
    success = failures == 0 and errors == 0
    
    if success:
        print(f"\n🎉 TOUS LES TESTS ONT RÉUSSI !")
        print("✅ Le système de détection d'intrusion est prêt !")
    else:
        print(f"\n🔧 CERTAINS TESTS ONT ÉCHOUÉ")
        print("⚠️ Veuillez examiner et corriger les problèmes ci-dessus")
    
    return success


def run_specific_test(test_name):
    """
    Exécute un module de test spécifique.
    
    Args:
        test_name (str): Nom du module de test (sans l'extension .py)
    
    Returns:
        bool: True si les tests ont réussi, False sinon
    """
    tests_dir = project_root / "tests"
    test_file = tests_dir / f"{test_name}.py"
    
    if not test_file.exists():
        print(f"❌ Fichier de test {test_name}.py non trouvé !")
        return False
    
    print(f"🔬 Exécution du test spécifique : {test_name}")
    print("=" * 50)
    
    try:
        spec = importlib.util.spec_from_file_location(test_name, test_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(module)
        
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        
        success = len(result.failures) == 0 and len(result.errors) == 0
        
        if success:
            print(f"\n✅ Tests {test_name} réussis !")
        else:
            print(f"\n❌ Tests {test_name} échoués !")
        
        return success
        
    except Exception as e:
        print(f"💥 Erreur lors de l'exécution de {test_name} : {e}")
        return False


def main():
    """Point d'entrée principal."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Exécute les tests pour le système de détection d'intrusion"
    )
    parser.add_argument(
        "test_name", 
        nargs="?", 
        help="Module de test spécifique à exécuter (ex: test_gpu_diagnostics)"
    )
    parser.add_argument(
        "--list", 
        action="store_true",
        help="Lister les modules de test disponibles"
    )
    
    args = parser.parse_args()
    
    if args.list:
        tests_dir = project_root / "tests"
        test_files = list(tests_dir.glob("test_*.py"))
        print("Modules de test disponibles :")
        for test_file in test_files:
            print(f"   • {test_file.stem}")
        return
    
    if args.test_name:
        success = run_specific_test(args.test_name)
    else:
        success = discover_and_run_tests()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()