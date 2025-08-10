#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test de l'encodage des caractères Unicode sur Windows.
"""

import sys
import io

# Configuration de l'encodage pour Windows
if sys.platform.startswith('win'):
    # Forcer UTF-8 pour Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def test_unicode_chars():
    """Teste l'affichage des caractères Unicode utilisés dans le projet."""
    
    print("🔍 Test d'encodage Unicode")
    print("=" * 40)
    print(f"Plateforme: {sys.platform}")
    print(f"Encodage stdout: {sys.stdout.encoding}")
    print()
    
    # Test des emojis utilisés dans le projet
    emojis_project = [
        ("🚀", "Fusée (script principal)"),
        ("✅", "Check vert (succès)"),
        ("❌", "X rouge (erreur)"),
        ("🔍", "Loupe (diagnostic)"),
        ("📊", "Graphique (résultats)"),
        ("🔬", "Microscope (tests)"),
        ("⚡", "Éclair (performance)"),
        ("🖥️", "Ordinateur (device)"),
        ("📁", "Dossier (structure)"),
        ("🎯", "Cible (objectifs)"),
        ("💡", "Ampoule (recommandations)")
    ]
    
    print("Emojis utilisés dans le projet:")
    for emoji, description in emojis_project:
        try:
            print(f"  {emoji} {description}")
        except UnicodeEncodeError as e:
            print(f"  ERREUR: {description} - {e}")
    
    print()
    print("✅ Test d'encodage terminé")

if __name__ == "__main__":
    test_unicode_chars()