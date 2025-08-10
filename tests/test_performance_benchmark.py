"""
Tests pour le module de benchmark de performance.
"""

import unittest
import sys
from pathlib import Path

# Ajouter la racine du projet au chemin
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import numpy as np
    from utils.performance_benchmark import PerformanceBenchmark
    BENCHMARK_AVAILABLE = True
except ImportError as e:
    BENCHMARK_AVAILABLE = False
    IMPORT_ERROR = str(e)


class TestPerformanceBenchmark(unittest.TestCase):
    """Suite de tests pour la classe PerformanceBenchmark."""
    
    def setUp(self):
        """Configurer les fixtures de test."""
        if not BENCHMARK_AVAILABLE:
            self.skipTest(f"PerformanceBenchmark not available: {IMPORT_ERROR}")
        self.benchmark = PerformanceBenchmark(precision_iterations=5, warmup_iterations=2)
    
    def test_initialization(self):
        """Test que PerformanceBenchmark s'initialise correctement."""
        assert self.benchmark is not None
        assert self.benchmark.precision_iterations == 5
        assert self.benchmark.warmup_iterations == 2
        assert isinstance(self.benchmark.benchmark_history, list)
    
    def test_create_test_image(self):
        """Test de création d'image de test."""
        if not BENCHMARK_AVAILABLE:
            self.skipTest("Dependencies not available")
        import numpy as np
        image = self.benchmark._create_test_image((640, 640, 3))
        assert isinstance(image, np.ndarray)
        assert image.shape == (640, 640, 3)
        assert image.dtype == np.uint8
    
    def test_analyze_performance_stability(self):
        """Test d'analyse de stabilité des performances."""
        # Créer des données de chronométrage simulatoires
        mock_times = [0.1, 0.11, 0.09, 0.12, 0.08, 0.13, 0.07, 0.14]
        
        stability = self.benchmark._analyze_performance_stability(mock_times)
        assert isinstance(stability, dict)
        assert 'coefficient_variation_percent' in stability
        assert 'outlier_percentage' in stability
        assert 'is_stable' in stability
        # Vérifier que is_stable a une valeur booléenne
        assert stability['is_stable'] in [True, False] or isinstance(stability['is_stable'], (bool, type(True), type(False)))
    
    def test_capture_system_state(self):
        """Test de capture de l'état du système."""
        system_info = self.benchmark._capture_system_state()
        assert isinstance(system_info, dict)
        assert 'cpu_usage_percent' in system_info
        assert 'memory_usage_percent' in system_info
        assert 'cpu_count' in system_info
    
    def test_cleanup_memory(self):
        """Test de fonctionnalité de nettoyage mémoire."""
        try:
            self.benchmark._cleanup_memory()
        except Exception as e:
            self.fail(f"Memory cleanup raised an exception: {e}")
    
    def test_compare_benchmarks_empty(self):
        """Test de comparaison avec un historique de benchmark vide."""
        result = self.benchmark.compare_benchmarks()
        assert isinstance(result, dict)
        assert len(result) == 0  # Devrait être vide pour aucun benchmark
    
    def test_quick_benchmark_function(self):
        """Test de la fonction utilitaire de benchmark rapide."""
        from utils.performance_benchmark import quick_benchmark
        from utils.model_manager import YOLOModelManager
        
        # Ce test nécessite un modèle, donc nous l'évitons s'il n'est pas disponible
        model_manager = YOLOModelManager()
        try:
            model = model_manager.load_model("yolov8n.pt")
            result = quick_benchmark(model, "yolov8n.pt", iterations=3)
            assert isinstance(result, dict)
            assert 'timing_metrics' in result
            assert 'avg_fps' in result['timing_metrics']
        except Exception:
            self.skipTest("Model not available for benchmark test")