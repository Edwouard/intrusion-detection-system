"""
Gestionnaire de device pour la détection automatique GPU/CPU.

Ce module centralise la logique de sélection du device optimal
selon la configuration matérielle disponible.
"""

import os
import torch
from typing import Optional, Dict, Any


class DeviceManager:
    """
    Gestionnaire intelligent pour la sélection du device de calcul.
    
    Cette classe encapsule la logique de détection automatique
    du device optimal (GPU/CPU) selon la disponibilité matérielle
    et les préférences utilisateur.
    """
    
    def __init__(self, verbose: bool = True):
        """
        Initialise le gestionnaire de device.
        
        Args:
            verbose: Active l'affichage des informations de détection
        """
        self.verbose = verbose
        self._device_cache = None
        self._device_info = {}
    
    def get_optimal_device(self, preference: Optional[str] = None) -> str:
        """
        Détermine le device optimal selon les préférences et la disponibilité.
        
        Args:
            preference: Préférence utilisateur ('auto', 'cpu', 'cuda', ou None)
            
        Returns:
            Device string ('cpu' ou 'cuda')
        """
        # Lecture de la préférence depuis l'environnement si non fournie
        if preference is None:
            preference = os.getenv('DEVICE', 'auto').lower()
        
        # Cache du résultat pour éviter les re-détections
        cache_key = f"device_{preference}"
        if self._device_cache and self._device_cache.get('key') == cache_key:
            return self._device_cache['device']
        
        # Logique de sélection
        if preference == 'cpu':
            selected_device = 'cpu'
            reason = "Forcé par configuration utilisateur"
        elif preference == 'cuda':
            if torch.cuda.is_available():
                selected_device = 'cuda'
                reason = "CUDA forcé et disponible"
            else:
                selected_device = 'cpu'
                reason = "CUDA demandé mais non disponible - fallback CPU"
        else:  # 'auto' ou valeur inconnue
            if torch.cuda.is_available():
                # Vérification additionnelle de la sanité GPU
                if self._test_gpu_health():
                    selected_device = 'cuda'
                    reason = "GPU détecté et fonctionnel"
                else:
                    selected_device = 'cpu'
                    reason = "GPU disponible mais problématique - fallback CPU"
            else:
                selected_device = 'cpu'
                reason = "Aucun GPU disponible"
        
        # Mise à jour du cache
        self._device_cache = {
            'key': cache_key,
            'device': selected_device,
            'reason': reason
        }
        
        # Affichage des informations
        if self.verbose:
            self._display_device_info(selected_device, reason)
        
        return selected_device
    
    def _test_gpu_health(self) -> bool:
        """
        Teste la sanité basique du GPU pour éviter les erreurs.
        
        Returns:
            True si le GPU est fonctionnel, False sinon
        """
        try:
            # Test simple d'allocation GPU
            test_tensor = torch.rand(100, 100).cuda()
            result = torch.matmul(test_tensor, test_tensor)
            torch.cuda.synchronize()
            
            # Nettoyage
            del test_tensor, result
            torch.cuda.empty_cache()
            
            return True
        except Exception:
            return False
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        Retourne les informations détaillées sur les devices disponibles.
        
        Returns:
            Dictionnaire avec les informations des devices
        """
        if self._device_info:
            return self._device_info
        
        info = {
            'cpu_available': True,
            'cpu_count': torch.get_num_threads(),
            'cuda_available': torch.cuda.is_available(),
            'cuda_device_count': 0,
            'cuda_devices': []
        }
        
        if torch.cuda.is_available():
            info['cuda_device_count'] = torch.cuda.device_count()
            
            for i in range(torch.cuda.device_count()):
                device_props = torch.cuda.get_device_properties(i)
                device_info = {
                    'id': i,
                    'name': device_props.name,
                    'memory_gb': device_props.total_memory / (1024**3),
                    'capability': f"{device_props.major}.{device_props.minor}"
                }
                info['cuda_devices'].append(device_info)
        
        self._device_info = info
        return info
    
    def _display_device_info(self, selected_device: str, reason: str):
        """
        Affiche les informations de sélection du device.
        
        Args:
            selected_device: Device sélectionné
            reason: Raison de la sélection
        """
        print(f"\n🖥️ SÉLECTION DU DEVICE DE CALCUL")
        print("=" * 50)
        print(f"Device sélectionné: {selected_device.upper()}")
        print(f"Raison: {reason}")
        
        if selected_device == 'cuda':
            device_info = self.get_device_info()
            gpu_info = device_info['cuda_devices'][0]  # GPU principal
            print(f"GPU: {gpu_info['name']}")
            print(f"Mémoire: {gpu_info['memory_gb']:.1f} GB")
            print(f"Capacité: {gpu_info['capability']}")
        else:
            print(f"Threads CPU: {torch.get_num_threads()}")
        
        print()
    
    def force_device(self, device: str) -> str:
        """
        Force l'utilisation d'un device spécifique.
        
        Args:
            device: Device à forcer ('cpu' ou 'cuda')
            
        Returns:
            Device effectivement utilisé
        """
        # Validation
        if device not in ['cpu', 'cuda']:
            raise ValueError(f"Device invalide: {device}. Utilisez 'cpu' ou 'cuda'.")
        
        if device == 'cuda' and not torch.cuda.is_available():
            if self.verbose:
                print("⚠️ CUDA non disponible - utilisation du CPU")
            return 'cpu'
        
        # Mise à jour du cache
        self._device_cache = {
            'key': f'forced_{device}',
            'device': device,
            'reason': f'Forcé manuellement: {device}'
        }
        
        if self.verbose:
            self._display_device_info(device, f'Forcé manuellement: {device}')
        
        return device
    
    def clear_cache(self):
        """Nettoie le cache de détection pour forcer une nouvelle détection."""
        self._device_cache = None
        self._device_info = {}


# Instance globale pour simplifier l'utilisation
device_manager = DeviceManager()

def get_device(preference: Optional[str] = None, verbose: bool = True) -> str:
    """
    Fonction utilitaire pour obtenir rapidement le device optimal.
    
    Args:
        preference: Préférence de device ('auto', 'cpu', 'cuda')
        verbose: Affichage des informations
        
    Returns:
        Device string ('cpu' ou 'cuda')
    """
    global device_manager
    device_manager.verbose = verbose
    return device_manager.get_optimal_device(preference)


if __name__ == "__main__":
    # Test de la détection automatique
    print("🧪 TEST DE DÉTECTION DE DEVICE")
    print("=" * 60)
    
    manager = DeviceManager(verbose=True)
    
    print("Test détection automatique:")
    device = manager.get_optimal_device('auto')
    
    print("\nTest forçage CPU:")
    device_cpu = manager.force_device('cpu')
    
    print("\nTest forçage CUDA:")
    device_cuda = manager.force_device('cuda')
    
    print("\nInformations détaillées:")
    info = manager.get_device_info()
    print(f"CPU disponible: {info['cpu_available']}")
    print(f"CUDA disponible: {info['cuda_available']}")
    if info['cuda_available']:
        print(f"Nombre de GPUs: {info['cuda_device_count']}")
        for gpu in info['cuda_devices']:
            print(f"  - {gpu['name']} ({gpu['memory_gb']:.1f} GB)")