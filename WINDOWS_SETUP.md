# 🔧 Configuration Windows - Encodage Unicode

## Problème d'encodage sur Windows

Si vous obtenez des erreurs `UnicodeEncodeError` avec les emojis, voici les solutions :

### Solution 1: Variables d'environnement (Recommandée)

Avant d'exécuter les scripts, définir ces variables :

```cmd
# Dans Command Prompt
set PYTHONIOENCODING=utf-8
python validate_system.py

# Dans PowerShell
$env:PYTHONIOENCODING="utf-8"
python validate_system.py
```

### Solution 2: Modification permanente

Ajouter à vos variables d'environnement système :
- Variable : `PYTHONIOENCODING`
- Valeur : `utf-8`

### Solution 3: Terminal moderne

Utiliser **Windows Terminal** (recommandé) au lieu de Command Prompt classique :
- Installation : Microsoft Store → "Windows Terminal"
- Support UTF-8 natif
- Meilleure compatibilité emojis

### Solution 4: PowerShell avec UTF-8

```powershell
# En début de session PowerShell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
python validate_system.py
```

## Scripts modifiés

Tous les scripts principaux ont été mis à jour avec une gestion automatique de l'encodage Windows :

- `validate_system.py`
- `validate_yolo.py` 
- `run_tests.py`
- `test_gpu.py`

## Test d'encodage

Pour vérifier que l'encodage fonctionne :

```bash
python test_encoding.py
```

## Configuration VS Code (optionnel)

Dans `.vscode/settings.json` :

```json
{
    "python.terminal.executeInFileDir": true,
    "terminal.integrated.env.windows": {
        "PYTHONIOENCODING": "utf-8"
    }
}
```