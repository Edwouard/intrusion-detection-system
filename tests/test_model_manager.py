"""
Tests pour le module de gestionnaire de modèles YOLO.
"""

import unittest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from utils.model_manager import YOLOModelManager
    MODEL_MANAGER_AVAILABLE = True
except ImportError as e:
    MODEL_MANAGER_AVAILABLE = False
    IMPORT_ERROR = str(e)


class TestYOLOModelManager(unittest.TestCase):
    """Suite de tests pour la classe YOLOModelManager."""
    
    def setUp(self):
        """Configure les fixtures de test."""
        if not MODEL_MANAGER_AVAILABLE:
            self.skipTest(f"YOLOModelManager not available: {IMPORT_ERROR}")
        self.model_manager = YOLOModelManager()
    
    def test_initialization(self):
        """Teste que YOLOModelManager s'initialise correctement."""
        assert self.model_manager is not None
        assert hasattr(self.model_manager, 'models_dir')
        assert self.model_manager.models_dir.exists()
    
    def test_list_available_models(self):
        """Teste le listage des modèles disponibles."""
        models = self.model_manager.list_available_models()
        assert isinstance(models, list)
        assert len(models) > 0
        
        # Vérifier la structure du modèle
        for model in models:
            assert isinstance(model, dict)
            assert 'model_name' in model
            assert 'size' in model
            assert 'available_locally' in model
    
    def test_get_model_info(self):
        """Teste l'obtention d'informations sur un modèle."""
        info = self.model_manager.get_model_info("yolov8n.pt")
        assert isinstance(info, dict)
        assert 'model_name' in info
        assert info['model_name'] == "yolov8n.pt"
    
    def test_get_recommended_model(self):
        """Test model recommendation system."""
        recommended = self.model_manager.get_recommended_model(target_fps=15)
        assert recommended in self.model_manager.available_models
        
        # Test different FPS targets
        high_fps_model = self.model_manager.get_recommended_model(target_fps=30)
        assert high_fps_model in self.model_manager.available_models
    
    def test_list_local_models(self):
        """Test listing locally available models."""
        local_models = self.model_manager.list_local_models()
        assert isinstance(local_models, list)
    
    def test_cleanup_old_models(self):
        """Test cleanup functionality."""
        # This should run without errors
        try:
            self.model_manager.cleanup_old_models()
        except Exception as e:
            self.fail(f"cleanup_old_models raised an exception: {e}")
    
    def test_model_directory_setup(self):
        """Test model directory setup and basic path operations."""
        # Test that models_dir exists
        assert self.model_manager.models_dir.exists()
        assert self.model_manager.models_dir.is_dir()
        
        # Test that we can construct paths within the models directory
        test_model_path = self.model_manager.models_dir / "yolov8n.pt"
        assert test_model_path.parent == self.model_manager.models_dir
        assert test_model_path.name == "yolov8n.pt"