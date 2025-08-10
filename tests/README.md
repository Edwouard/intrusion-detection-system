# Tests - Système de Détection d'Intrusion

Ce répertoire contient les tests unitaires et d'intégration pour le système de détection d'intrusion YOLOv8.

## Structure des Tests

```
tests/
├── README.md                    # Ce fichier
├── __init__.py                 # Package marker
├── test_gpu_diagnostics.py     # Tests pour le module de diagnostic GPU
├── test_model_manager.py       # Tests pour le gestionnaire de modèles
├── test_performance_benchmark.py # Tests pour les benchmarks de performance
└── test_integration.py         # Tests d'intégration globaux
```

## Exécution des Tests

### Option 1: Avec pytest (recommandé)
```bash
# Installer pytest si nécessaire
pip install pytest pytest-cov

# Tous les tests
pytest

# Tests rapides seulement (exclut les tests lents)
pytest -m "not slow"

# Test spécifique
pytest tests/test_gpu_diagnostics.py

# Avec couverture de code
pytest --cov=utils --cov-report=html
```

### Option 2: Script de tests intégré
```bash
# Tous les tests
python run_tests.py

# Test spécifique
python run_tests.py test_gpu_diagnostics

# Lister les tests disponibles
python run_tests.py --list
```

## Types de Tests

### Tests Unitaires
- `test_gpu_diagnostics.py` : Tests des fonctions de diagnostic GPU/CUDA
- `test_model_manager.py` : Tests du gestionnaire de modèles YOLO
- `test_performance_benchmark.py` : Tests des outils de benchmark

### Tests d'Intégration
- `test_integration.py` : Tests de l'interaction entre modules, structure des fichiers, et workflow global

## Marqueurs de Tests

- `@pytest.mark.slow` : Tests qui prennent plus de temps (benchmarks avec modèles)
- `@pytest.mark.integration` : Tests d'intégration
- `@pytest.mark.unit` : Tests unitaires

## Configuration

La configuration pytest se trouve dans `pytest.ini` à la racine du projet.

## Contribution

Lors de l'ajout de nouvelles fonctionnalités :

1. Créez des tests unitaires pour chaque nouvelle fonction/classe
2. Ajoutez des tests d'intégration si nécessaire  
3. Utilisez les marqueurs appropriés (`@pytest.mark.slow`, etc.)
4. S'assurer que tous les tests passent avant de commiter

## Dépannage

### Problèmes d'import
En cas d'erreurs d'import, vérifier que les tests sont exécutés depuis la racine du projet.

### Tests lents
Les tests marqués `@pytest.mark.slow` nécessitent des modèles YOLO et peuvent prendre plusieurs minutes. Utilisez `-m "not slow"` pour les exclure lors du développement.

### Dépendances manquantes  
Installez les dépendances de développement :
```bash
pip install -e ".[dev]"
```