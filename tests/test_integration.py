"""
Tests d'intégration pour le système de détection d'intrusions.
"""

import unittest
import sys
from pathlib import Path

# Ajouter la racine du projet au chemin
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from utils.gpu_diagnostics import CUDADiagnostics
    from utils.model_manager import YOLOModelManager  
    from utils.performance_benchmark import PerformanceBenchmark
    INTEGRATION_AVAILABLE = True
except ImportError as e:
    INTEGRATION_AVAILABLE = False
    IMPORT_ERROR = str(e)


class TestIntegration(unittest.TestCase):
    """Suite de tests d'intégration."""
    
    def test_modules_import_correctly(self):
        """Test que tous les modules peuvent être importés sans conflits."""
        if not INTEGRATION_AVAILABLE:
            self.skipTest(f"Integration modules not available: {IMPORT_ERROR}")
        # Ce test vérifie que tous les modules peuvent être importés simultanément
        diagnostics = CUDADiagnostics(verbose=False)
        model_manager = YOLOModelManager()
        benchmark = PerformanceBenchmark()
        
        assert diagnostics is not None
        assert model_manager is not None
        assert benchmark is not None
    
    def test_modules_interact_correctly(self):
        """Test d'interaction de base entre les modules."""
        if not INTEGRATION_AVAILABLE:
            self.skipTest(f"Integration modules not available: {IMPORT_ERROR}")
        diagnostics = CUDADiagnostics(verbose=False)
        model_manager = YOLOModelManager()
        
        # Test que le diagnostic peut analyser l'environnement Python
        python_env = diagnostics.diagnose_python_environment()
        assert isinstance(python_env, dict)
        
        # Test que le gestionnaire de modèles peut fournir des recommandations
        recommended_model = model_manager.get_recommended_model(target_fps=15)
        assert recommended_model in model_manager.available_models
        
        # Test que les informations du modèle peuvent être récupérées pour le modèle recommandé
        model_info = model_manager.get_model_info(recommended_model)
        assert isinstance(model_info, dict)
        assert model_info['model_name'] == recommended_model
    
    def test_directory_structure(self):
        """Test que les répertoires requis existent ou peuvent être créés."""
        project_root = Path(__file__).parent.parent
        
        required_dirs = [
            "utils",
            "data",
            "results"
        ]
        
        for dir_name in required_dirs:
            dir_path = project_root / dir_name
            if not dir_path.exists():
                dir_path.mkdir(parents=True)
            assert dir_path.exists()
            assert dir_path.is_dir()
    
    def test_main_script_syntax(self):
        """Test que le script de validation principal a une syntaxe correcte."""
        main_script = Path(__file__).parent.parent / "validate_yolo.py"
        assert main_script.exists()
        
        with open(main_script, 'r', encoding='utf-8') as f:
            content = f.read()
        
        try:
            compile(content, str(main_script), 'exec')
        except SyntaxError as e:
            self.fail(f"Syntax error in main script: {e}")
    
    def test_full_validation_workflow(self):
        """Test d'une version simplifiée du flux de validation complet."""
        # Importer la classe validatrice principale
        sys.path.insert(0, str(Path(__file__).parent.parent))
        
        try:
            from validate_yolo import YOLOValidator
            
            validator = YOLOValidator()
            assert validator is not None
            
            # Test que tous les composants s'initialisent
            assert validator.model_manager is not None
            assert validator.diagnostics is not None
            assert validator.benchmark is not None
            assert validator.results_dir.exists()
            
        except ImportError as e:
            if 'ultralytics' in str(e) or 'torch' in str(e) or 'numpy' in str(e):
                self.skipTest(f"Dependencies not available for full validation: {e}")
            else:
                self.fail(f"Unexpected import error: {e}")
        except Exception as e:
            self.fail(f"Failed to initialize YOLOValidator: {e}")