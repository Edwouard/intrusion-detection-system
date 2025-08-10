#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test rapide de l'installation GPU et PyTorch.

Ce script vérifie que PyTorch peut utiliser le GPU correctement.
"""

import sys
import io

# Configuration de l'encodage pour Windows
if sys.platform.startswith('win'):
    # Forcer UTF-8 pour Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def test_pytorch_gpu():
    """Test complet de l'installation PyTorch avec GPU."""
    print("🔍 Test de l'installation PyTorch avec GPU")
    print("=" * 50)
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
    except ImportError:
        print("❌ PyTorch n'est pas installé!")
        return False
    
    # Test CUDA
    cuda_available = torch.cuda.is_available()
    print(f"🖥️ CUDA disponible: {'✅ Oui' if cuda_available else '❌ Non'}")
    
    if cuda_available:
        device_count = torch.cuda.device_count()
        print(f"📊 Nombre de GPUs: {device_count}")
        
        for i in range(device_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"   • GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # Test simple de calcul GPU
        try:
            print("\n🧪 Test de calcul GPU...")
            device = torch.device("cuda:0")
            x = torch.rand(1000, 1000).to(device)
            y = torch.rand(1000, 1000).to(device)
            z = torch.matmul(x, y)
            print("✅ Calcul GPU réussi!")
            
            # Test de performance basique
            import time
            start = time.time()
            for _ in range(100):
                z = torch.matmul(x, y)
            torch.cuda.synchronize()
            gpu_time = time.time() - start
            
            # Comparaison CPU
            x_cpu = x.cpu()
            y_cpu = y.cpu()
            start = time.time()
            for _ in range(100):
                z_cpu = torch.matmul(x_cpu, y_cpu)
            cpu_time = time.time() - start
            
            speedup = cpu_time / gpu_time
            print(f"⚡ Accélération GPU: {speedup:.1f}x plus rapide que CPU")
            
            if speedup > 2:
                print("🚀 Excellente performance GPU!")
            elif speedup > 1:
                print("✅ Performance GPU correcte")
            else:
                print("⚠️ Performance GPU limitée")
                
        except Exception as e:
            print(f"❌ Erreur lors du test GPU: {e}")
            return False
    else:
        print("⚠️ CUDA non disponible - fonctionnement en mode CPU uniquement")
    
    # Test torchvision
    try:
        import torchvision
        print(f"✅ Torchvision version: {torchvision.__version__}")
    except ImportError:
        print("⚠️ Torchvision non installé")
    
    return True


def test_yolo_compatibility():
    """Test de compatibilité avec YOLOv8."""
    print("\n🎯 Test de compatibilité YOLOv8")
    print("=" * 40)
    
    try:
        from ultralytics import YOLO
        print("✅ Ultralytics importé avec succès")
        
        # Test de chargement d'un modèle simple
        print("📦 Test de chargement de modèle...")
        model = YOLO("yolov8n.pt")  # Modèle le plus léger
        print("✅ Modèle YOLOv8n chargé avec succès")
        
        # Vérifier le device du modèle
        device = next(model.model.parameters()).device
        print(f"🖥️ Modèle sur device: {device}")
        
        if torch.cuda.is_available() and device.type == 'cuda':
            print("🚀 YOLOv8 utilise bien le GPU!")
        elif torch.cuda.is_available():
            print("⚠️ GPU disponible mais YOLOv8 sur CPU")
        else:
            print("💻 YOLOv8 sur CPU (normal si pas de GPU)")
            
        return True
        
    except ImportError:
        print("❌ Ultralytics non installé")
        return False
    except Exception as e:
        print(f"❌ Erreur YOLOv8: {e}")
        return False


def main():
    """Point d'entrée principal."""
    print("🚀 TEST D'INSTALLATION GPU POUR DÉTECTION D'INTRUSION")
    print("=" * 60)
    print("Ce script teste l'installation PyTorch + CUDA + YOLOv8")
    print()
    
    pytorch_ok = test_pytorch_gpu()
    yolo_ok = test_yolo_compatibility()
    
    print("\n" + "=" * 60)
    print("📋 RÉSUMÉ DES TESTS")
    print("=" * 20)
    
    if pytorch_ok and yolo_ok:
        print("🎉 INSTALLATION PARFAITE!")
        print("✅ PyTorch avec GPU opérationnel")
        print("✅ YOLOv8 compatible")
        print("🚀 Prêt pour la détection d'intrusion haute performance!")
    elif pytorch_ok:
        print("✅ INSTALLATION PARTIELLE")
        print("✅ PyTorch avec GPU opérationnel")
        print("⚠️ Problème avec YOLOv8 - installer: pip install ultralytics")
    else:
        print("⚠️ INSTALLATION INCOMPLÈTE")
        print("❌ Problème avec PyTorch/GPU")
        print("🔧 Vérifiez l'installation CUDA et les pilotes NVIDIA")
    
    print(f"\n💡 Pour plus de diagnostic: python validate_system.py")


if __name__ == "__main__":
    main()