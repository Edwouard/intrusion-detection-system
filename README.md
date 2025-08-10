# Système de Détection d'Intrusion YOLOv8

![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![YOLO](https://img.shields.io/badge/YOLOv8-Ultralytics-yellow)
![Status](https://img.shields.io/badge/Status-Infrastructure%20Complete-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)

Un système de détection d'intrusion basé sur YOLOv8 avec architecture modulaire et outils de validation complets.

## 📋 Table des Matières

- [Aperçu](#aperçu)
- [État du Projet](#état-du-projet)
- [Installation](#installation)
- [Usage](#usage)
- [Tests](#tests)
- [Structure du Projet](#structure-du-projet)
- [Modules](#modules)
- [Configuration](#configuration)
- [Contribution](#contribution)

## 🎯 Aperçu

Ce projet implémente un système de détection d'intrusion utilisant les modèles YOLOv8 pour l'analyse vidéo en temps réel. Il inclut des outils complets de diagnostic système, de gestion de modèles, et de benchmarking des performances.

### Fonctionnalités principales

- ✅ **Diagnostic système CUDA/GPU** complet
- ✅ **Gestion automatique des modèles YOLOv8** 
- ✅ **Benchmarking de performance** avec métriques détaillées
- ✅ **Support webcam** pour tests en temps réel
- ✅ **Architecture modulaire** pour la réutilisabilité
- ✅ **Suite de tests complète** (unittest + pytest)
- ✅ **Validation système automatisée**

## 📊 État du Projet

### Semaine 1 : Setup et Validation Modèle ✅ **TERMINÉE**

- [x] Installation environnement (YOLOv8, OpenCV, PyTorch)
- [x] Tests YOLOv8 sur dataset de référence (COCO validation)
- [x] Benchmarking performance : précision, vitesse, mémoire
- [x] Optimisation modèle (YOLOv8n vs YOLOv8s vs YOLOv8m)
- [x] Architecture modulaire et outils de diagnostic
- [x] Suite de tests complète (31 tests)
- [x] Documentation et validation système

### Semaine 2 : Pipeline Détection Temps Réel (En cours)

- [ ] Intégration webcam + détection continue
- [ ] Optimisation FPS (threading, batch processing)
- [ ] Gestion des seuils de confiance dynamiques
- [ ] Filtrage intelligent des faux positifs

## 🚀 Installation

### Prérequis

- Python 3.9 à 3.11
- GPU NVIDIA (optionnel, mais recommandé)
- Pilotes NVIDIA et CUDA 12.x (pour accélération GPU)

### Installation basique

```bash
# Cloner le projet
git clone <repository-url>
cd intrusion-detection

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows

# Installer les dépendances
pip install -e .
```

### Installation avec support GPU (recommandé)

```bash
# Installation complète avec support CUDA 11.8
pip install -e ".[gpu,dev]"

# Ou manuellement
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -e ".[dev]"
```

### Installation CPU uniquement

```bash
# Pour développement ou serveurs sans GPU
pip install -e ".[cpu,dev]"
```

### Installation développement uniquement

```bash
# Tests et développement sans PyTorch
pip install -e ".[dev]"
```

### Dépendances principales

- `ultralytics` - Framework YOLOv8
- `opencv-python` - Traitement vidéo  
- `numpy` - Calculs numériques
- `psutil` - Monitoring système
- `python-dotenv` - Variables d'environnement

### Dépendances PyTorch (optionnelles)

- `torch` - Deep learning avec support CUDA 11.8 ou CPU
- `torchvision` - Utilitaires vision par ordinateur
- `torchaudio` - Traitement audio (optionnel)

## 💻 Usage

### Vérification de l'installation

```bash
# Vérifier que PyTorch détecte le GPU
python -c "import torch; print(f'CUDA disponible: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"Aucun\"}')"

# Validation système complète
python validate_system.py
```

### Validation complète du système

```bash
# Validation complète avec rapport détaillé
python validate_yolo.py

# Validation système simplifiée
python validate_system.py
```

### Exemples d'utilisation des modules

```python
# Diagnostic GPU
from utils.gpu_diagnostics import CUDADiagnostics

diagnostics = CUDADiagnostics()
results = diagnostics.run_complete_diagnosis()
print(f"Statut GPU: {results['overall_status']}")

# Gestion de modèles
from utils.model_manager import YOLOModelManager

manager = YOLOModelManager()
model = manager.load_model("yolov8n.pt")
recommended = manager.get_recommended_model(target_fps=15)

# Benchmarking
from utils.performance_benchmark import PerformanceBenchmark

benchmark = PerformanceBenchmark()
results = benchmark.benchmark_model(model, "yolov8n.pt", iterations=50)
print(f"FPS moyen: {results['timing_metrics']['avg_fps']:.1f}")
```

## 🧪 Tests

Le projet dispose d'une suite complète de tests couvrant tous les modules.

### Lancer tous les tests

```bash
# Avec pytest (recommandé)
pytest

# Avec le runner intégré (ne nécessite pas pytest)
python run_tests.py

# Tests rapides seulement (exclut les tests lents)
pytest -m "not slow"
```

### Tests spécifiques

```bash
# Test d'un module spécifique
pytest tests/test_gpu_diagnostics.py
python run_tests.py test_gpu_diagnostics

# Tests basiques uniquement (sans dépendances lourdes)
pytest tests/test_basic.py

# Avec couverture de code
pytest --cov=utils --cov-report=html
```

### Résultats des tests

- **31 tests** au total
- **Tests basiques** : Fonctionnent sans dépendances (6 tests)
- **Tests complets** : Nécessitent ultralytics, torch, etc.
- **Gestion intelligente** : Skip automatique si dépendances manquantes

## 📁 Structure du Projet

```
intrusion-detection/
├── README.md                    # 📖 Ce fichier
├── WINDOWS_SETUP.md            # 🔧 Guide configuration Windows
├── pyproject.toml              # 📦 Configuration du projet
├── pytest.ini                 # 🧪 Configuration des tests
├── .env.example               # ⚙️ Template de configuration
├── validate_yolo.py            # 🚀 Script principal de validation
├── validate_system.py          # 🔧 Validation système
├── run_tests.py               # ⚡ Runner de tests autonome
├── test_gpu.py                # 🔬 Test GPU rapide
├── test_encoding.py           # 🔤 Test d'encodage Unicode
├── .gitignore                 # 🚫 Fichiers à ignorer
├──
├── src/                       # 📂 Code source principal
│   └── detection_core/        # 🎯 Module de détection core
├──
├── utils/                     # 🛠️ Modules utilitaires
│   ├── gpu_diagnostics.py     # 🖥️ Diagnostic CUDA/GPU
│   ├── model_manager.py       # 📦 Gestion des modèles YOLOv8
│   ├── performance_benchmark.py # ⚡ Benchmarking de performance
│   ├── device_manager.py      # 🖥️ Détection automatique GPU/CPU
│   └── report_manager.py      # 📄 Gestion automatique des rapports
├──
├── tests/                     # 🧪 Suite de tests
│   ├── README.md              # 📖 Documentation des tests
│   ├── __init__.py
│   ├── test_basic.py          # 🔧 Tests basiques (sans dépendances)
│   ├── test_gpu_diagnostics.py
│   ├── test_model_manager.py
│   ├── test_performance_benchmark.py
│   └── test_integration.py    # 🔗 Tests d'intégration
├──
├── data/                      # 📊 Données et modèles
│   ├── models/                # 🤖 Modèles YOLOv8 (auto-téléchargés)
│   ├── test_images/           # 🖼️ Images de test
│   └── test_videos/           # 🎥 Vidéos de test
├──
├── notebooks/                 # 📓 Notebooks d'expérimentation
├──
└── results/                   # 📈 Résultats et rapports
    ├── detection_samples/     # 🎯 Échantillons de détection
    └── validation_reports/    # 📋 Rapports complets (validation + benchmarks + diagnostics)
```

## 🛠️ Modules

### `utils.gpu_diagnostics`

**Diagnostic complet de l'environnement CUDA/GPU**

- Détection automatique des pilotes NVIDIA
- Vérification du toolkit CUDA
- Analyse de l'environnement Python
- Génération de recommandations d'optimisation

### `utils.model_manager` 

**Gestionnaire intelligent des modèles YOLOv8**

- Téléchargement automatique des modèles
- Organisation et nettoyage des fichiers
- Recommandations basées sur les performances
- Support de tous les modèles YOLOv8 (n, s, m, l, x)

### `utils.performance_benchmark`

**Benchmarking précis des performances**

- Mesures de latence et FPS haute précision
- Analyse de stabilité et variabilité  
- Métriques de consommation mémoire
- Comparaisons entre modèles
- Export des rapports détaillés

### `utils.report_manager`

**Gestion automatique des rapports de validation**

- Nettoyage automatique des anciens rapports
- Conservation du dernier rapport par type
- Optimisation de l'espace disque
- Intégration transparente avec les scripts de validation

## ⚙️ Configuration

### Variables d'environnement

Créez un fichier `.env` à partir du template (détection automatique par défaut) :

```bash
# Copier le template
cp .env.example .env
```

Principales variables configurables :

```env
# Détection automatique du device (recommandé)
DEVICE=auto                    # auto, cpu, ou cuda

# Configuration de la caméra
CAMERA_INDEX=0
CAMERA_WIDTH=640
CAMERA_HEIGHT=480

# Configuration des modèles
YOLO_MODEL=yolov8n.pt         # yolov8n.pt, yolov8s.pt, yolov8m.pt
CONFIDENCE_THRESHOLD=0.5
IOU_THRESHOLD=0.45

# Configuration des benchmarks
BENCHMARK_ITERATIONS=50
SAVE_DETECTION_IMAGES=true

# Debug et développement
DEBUG=false
LOG_LEVEL=INFO
```

### Détection automatique du device

Le système détecte automatiquement le meilleur device :
- **CUDA** : Si GPU NVIDIA + drivers + PyTorch CUDA disponibles
- **CPU** : Fallback automatique si problème GPU
- **Manuel** : Force `DEVICE=cpu` ou `DEVICE=cuda` si nécessaire

### Configuration avancée

Modifiez `pyproject.toml` pour ajuster :
- Versions des dépendances
- Configuration de build
- Métadonnées du projet

## 🔍 Diagnostic et Dépannage

### Problèmes courants

1. **ImportError: No module named 'ultralytics'**
   ```bash
   pip install ultralytics
   ```

2. **Erreurs CUDA**
   ```bash
   # Vérifier l'installation CUDA
   python validate_system.py
   # Diagnostic détaillé
   python -c "from utils.gpu_diagnostics import CUDADiagnostics; CUDADiagnostics().run_complete_diagnosis()"
   ```

3. **Performances faibles**
   ```bash
   # Benchmark complet
   python validate_yolo.py
   # Voir les recommandations dans results/validation_reports/
   ```

### Outils de diagnostic

- `validate_system.py` - Validation rapide du système
- `validate_yolo.py` - Validation complète avec benchmarks
- `python run_tests.py` - Tests de tous les modules

## 🤝 Contribution

### Développement

1. **Fork** le projet
2. **Créer** une branche feature (`git checkout -b feature/amazing-feature`)
3. **Installer** les dépendances dev (`pip install -e ".[dev]"`)
4. **Développer** en suivant les conventions du code existant
5. **Tester** (`python run_tests.py` ou `pytest`)
6. **Commit** (`git commit -m 'Add amazing feature'`)
7. **Push** (`git push origin feature/amazing-feature`)
8. **Créer** une Pull Request

### Standards de code

- **Style** : Suivre les conventions du projet existant
- **Tests** : Ajouter des tests pour les nouvelles fonctionnalités
- **Documentation** : Documenter les nouvelles APIs
- **Commits** : Messages clairs et descriptifs

### Tests avant contribution

```bash
# Vérifier que tous les tests passent
python run_tests.py

# Vérifier la syntaxe et structure
python validate_system.py

# Si pytest disponible, lancer avec couverture
pytest --cov=utils
```

## 📊 Métriques du Projet

- **Modules** : 5 modules utilitaires (gpu_diagnostics, model_manager, performance_benchmark, device_manager, report_manager)
- **Tests** : 5 modules de test (couverture complète des fonctionnalités)
- **Scripts** : 6 scripts principaux (validation, tests, diagnostics, encodage)
- **Configuration** : Détection automatique GPU/CPU, gestion automatique des rapports
- **Dependencies** : 6 dépendances principales + optionnelles GPU/CPU
- **Compatibilité** : Python 3.9-3.11
- **Plateformes** : Windows, Linux, macOS (encodage UTF-8 automatique)

## 📄 Licence

Ce projet est sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.

## 🙏 Remerciements

- **Ultralytics** pour le framework YOLOv8
- **OpenCV** pour le traitement vidéo
- **PyTorch** pour le deep learning
- **La communauté Python** pour les outils et bibliothèques

---

📧 **Contact** : Pour questions ou support, ouvrir une issue sur GitHub.

🔄 **Status** : Projet actif, Semaine 1 terminée, Semaine 2 en cours.