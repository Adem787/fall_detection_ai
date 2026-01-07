# 🏥 Système de Détection de Chutes par IA

Système intelligent de détection de chutes utilisant l'apprentissage automatique (KNN) et des capteurs IMU.

## 🎯 Fonctionnalités

- Détection automatique de chutes en temps réel
- API REST avec Flask
- Interface web intuitive
- Support fichiers .mat et données JSON
- Analyse de 6 capteurs IMU (accéléromètres + gyroscopes)

## 🛠️ Technologies

- **Backend** : Python, Flask, scikit-learn
- **Frontend** : HTML, CSS, JavaScript
- **Machine Learning** : K-Nearest Neighbors (KNN)
- **Données** : Capteurs IMU (ax, ay, az, droll, dpitch, dyaw)

## 📦 Installation

1. Cloner le repository
```bash
git clone https://github.com/VOTRE-USERNAME/fall-detection-ai.git
cd fall-detection-ai
```

2. Installer les dépendances
```bash
pip install -r requirements.txt
```

3. Lancer l'API
```bash
python app.py
```

4. Ouvrir `index.html` dans un navigateur

## 🚀 Utilisation

### Via Interface Web
1. Ouvrir `index.html`
2. Choisir entre fichier .mat ou données JSON
3. Analyser les données
4. Voir le résultat : CHUTE ou NON-CHUTE

### Via API
```python
import requests

# Prédiction avec données JSON
data = {
    "ax": [...],
    "ay": [...],
    "az": [...],
    "droll": [...],
    "dpitch": [...],
    "dyaw": [...]
}

response = requests.post('http://127.0.0.1:5000/predict', json=data)
print(response.json())
```

## 📊 Structure du Projet
```
fall-detection-api/
├── app.py              # API Flask
├── knn_model.pkl       # Modèle KNN entraîné
├── scaler.pkl          # Normalisateur de données
├── requirements.txt    # Dépendances Python
├── index.html          # Interface web
├── uploads/            # Dossier pour fichiers temporaires
└── README.md          # Documentation
```

## 🎓 Auteurs

Projet réalisé dans le cadre de [Nom de votre formation/école]

## 📝 Licence

[MIT / GPL / Autre]
```

---

## 🚫 **Étape 6 : Créer un fichier .gitignore**

Créez un fichier nommé **`.gitignore`** pour ne pas uploader les fichiers inutiles :
```
# Environnement virtuel
venv/
env/
ENV/

# Fichiers Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
.Python

# Uploads temporaires
uploads/*
!uploads/.gitkeep

# IDE
.vscode/
.idea/
*.swp
*.swo

# Système
.DS_Store
Thumbs.db

# Logs
*.log