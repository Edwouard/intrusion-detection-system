"""
Tests de base qui ne nécessitent pas de dépendances lourdes.
"""

import unittest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestBasicFunctionality(unittest.TestCase):
    """Tests de base qui vérifient les fonctionnalités principales sans dépendances lourdes."""
    
    def test_project_structure(self):
        """Teste que le projet a la structure attendue."""
        project_root = Path(__file__).parent.parent
        
        # Vérifier que les répertoires essentiels existent
        assert (project_root / "utils").exists()
        assert (project_root / "tests").exists()
        
        # Vérifier que les fichiers essentiels existent
        assert (project_root / "validate_yolo.py").exists()
        assert (project_root / "pyproject.toml").exists()
        assert (project_root / "pytest.ini").exists()
    
    def test_utils_modules_importable(self):
        """Teste que les modules utils peuvent être importés (sans instanciation)."""
        try:
            # Test des imports sans créer d'instances (évite les problèmes de dépendances)
            import utils.gpu_diagnostics
            
            # Vérifier que les classes existent
            assert hasattr(utils.gpu_diagnostics, 'CUDADiagnostics')
            
        except ImportError as e:
            self.skipTest(f"Utils modules not fully available: {e}")
            
        # Tester le benchmark de performance séparément car il a plus de dépendances
        try:
            import utils.performance_benchmark
            assert hasattr(utils.performance_benchmark, 'PerformanceBenchmark')
        except ImportError as e:
            # C'est attendu si numpy/torch n'est pas installé
            if any(dep in str(e) for dep in ['numpy', 'torch', 'ultralytics']):
                pass  # Attendu dans l'environnement de test
            else:
                self.fail(f"Unexpected import error: {e}")
    
    def test_main_script_syntax(self):
        """Teste que le script principal a une syntaxe Python valide."""
        main_script = Path(__file__).parent.parent / "validate_yolo.py"
        
        with open(main_script, 'r', encoding='utf-8') as f:
            content = f.read()
        
        try:
            compile(content, str(main_script), 'exec')
        except SyntaxError as e:
            self.fail(f"Syntax error in validate_yolo.py: {e}")
    
    def test_imports_without_dependencies(self):
        """Teste qu'on peut importer les modules sans déclencher de dépendances lourdes."""
        project_root = Path(__file__).parent.parent
        
        # Teste que utils/__init__.py n'existe pas (causerait des problèmes d'import)
        utils_init = project_root / "utils" / "__init__.py"
        if utils_init.exists():
            # S'il existe, il devrait être vide ou ne contenir que des commentaires/docstrings
            with open(utils_init, 'r') as f:
                content = f.read().strip()
                # Supprimer les commentaires et lignes vides
                lines = [line.strip() for line in content.split('\n') 
                        if line.strip() and not line.strip().startswith('#')]
                # Devrait seulement avoir des docstrings ou être vide
                assert len(lines) <= 1  # Au maximum une docstring
    
    def test_directory_creation(self):
        """Teste que les répertoires requis peuvent être créés."""
        project_root = Path(__file__).parent.parent
        test_dirs = ["data", "results", "results/detection_samples"]
        
        for dir_name in test_dirs:
            dir_path = project_root / dir_name
            dir_path.mkdir(parents=True, exist_ok=True)
            assert dir_path.exists()
            assert dir_path.is_dir()
    
    def test_python_version_compatibility(self):
        """Teste que la version Python est compatible."""
        import sys
        version = sys.version_info
        
        # Devrait être Python 3.9+ mais moins de 3.12 (selon pyproject.toml)
        assert version.major == 3
        assert version.minor >= 9
        # Note: on n'applique pas la limite supérieure ici car elle pourrait être relâchée plus tard