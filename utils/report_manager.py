#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gestionnaire de rapports pour conserver uniquement les versions les plus récentes.
"""

import os
import glob
import re
from pathlib import Path
from typing import Dict, List


def clean_old_reports(reports_dir: Path, keep_latest_count: int = 1) -> Dict[str, int]:
    """
    Nettoie les anciens rapports en gardant seulement les plus récents pour chaque type.
    
    Args:
        reports_dir: Répertoire contenant les rapports
        keep_latest_count: Nombre de rapports à conserver par type (défaut: 1)
    
    Returns:
        Dict contenant le nombre de fichiers supprimés par type
    """
    if not reports_dir.exists():
        return {}
    
    # Grouper les rapports par type
    report_groups = {}
    pattern = re.compile(r'^(\w+)_validation_(\d{8}_\d{6})\.json$')
    
    for file_path in reports_dir.glob('*.json'):
        match = pattern.match(file_path.name)
        if match:
            report_type = match.group(1)
            timestamp = match.group(2)
            
            if report_type not in report_groups:
                report_groups[report_type] = []
            
            report_groups[report_type].append((timestamp, file_path))
    
    deleted_counts = {}
    
    # Pour chaque type, garder seulement les plus récents
    for report_type, reports in report_groups.items():
        # Trier par timestamp (les plus récents en premier)
        reports.sort(key=lambda x: x[0], reverse=True)
        
        # Supprimer les anciens (garder seulement keep_latest_count)
        reports_to_delete = reports[keep_latest_count:]
        deleted_count = 0
        
        for timestamp, file_path in reports_to_delete:
            try:
                file_path.unlink()
                deleted_count += 1
                print(f"   🗑️ Supprimé : {file_path.name}")
            except OSError as e:
                print(f"   ⚠️ Erreur suppression {file_path.name}: {e}")
        
        deleted_counts[report_type] = deleted_count
        
        if deleted_count > 0:
            latest_kept = reports[0][1].name if reports else "aucun"
            print(f"   ✅ Type '{report_type}': {deleted_count} supprimés, gardé '{latest_kept}'")
    
    return deleted_counts


def main():
    """Point d'entrée pour le nettoyage manuel."""
    project_root = Path(__file__).parent.parent
    reports_dir = project_root / "results" / "validation_reports"
    
    print("🧹 NETTOYAGE DES RAPPORTS DE VALIDATION")
    print("=" * 50)
    
    if not reports_dir.exists():
        print("   ⚠️ Aucun répertoire de rapports trouvé")
        return
    
    # Compter les fichiers avant
    total_before = len(list(reports_dir.glob('*.json')))
    print(f"   📊 Rapports actuels : {total_before}")
    
    # Nettoyer
    deleted_counts = clean_old_reports(reports_dir, keep_latest_count=1)
    
    # Compter les fichiers après
    total_after = len(list(reports_dir.glob('*.json')))
    total_deleted = sum(deleted_counts.values())
    
    print(f"\n📈 RÉSUMÉ DU NETTOYAGE")
    print("-" * 25)
    print(f"   Avant : {total_before} rapports")
    print(f"   Après : {total_after} rapports")
    print(f"   Supprimés : {total_deleted} rapports")
    
    if total_deleted > 0:
        print(f"\n✅ Nettoyage terminé ! Espace libéré.")
    else:
        print(f"\n✨ Aucun nettoyage nécessaire.")


if __name__ == "__main__":
    main()