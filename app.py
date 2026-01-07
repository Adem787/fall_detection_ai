"""
API Flask pour la détection de chutes
Nécessite: knn_model.pkl et scaler.pkl dans le même dossier
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import scipy.io
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)  # Permettre les requêtes depuis le frontend

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mat'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Créer le dossier uploads s'il n'existe pas
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Charger le modèle et le scaler au démarrage
print("📦 Chargement du modèle...")
try:
    with open('knn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✅ Modèle chargé avec succès!")
except Exception as e:
    print(f"❌ Erreur lors du chargement: {e}")
    model = None
    scaler = None


def allowed_file(filename):
    """Vérifier si le fichier est autorisé"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_features(data):
    """Extraire les features à partir des données des capteurs"""
    # Empiler les données des capteurs
    features_data = np.hstack([
        data['ax'], data['ay'], data['az'],
        data['droll'], data['dpitch'], data['dyaw']
    ])
    
    # Calculer les statistiques pour chaque capteur
    features = []
    for col in range(features_data.shape[1]):
        signal = features_data[:, col]
        features.extend([
            np.mean(signal),
            np.std(signal),
            np.min(signal),
            np.max(signal),
            np.median(signal),
            np.percentile(signal, 25),
            np.percentile(signal, 75)
        ])
    
    return features


def predict_fall(features):
    """Prédire si c'est une chute"""
    if model is None or scaler is None:
        return None, None
    
    # Normaliser
    features_scaled = scaler.transform([features])
    
    # Prédire
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    return int(prediction), probabilities.tolist()


@app.route('/')
def home():
    """Page d'accueil de l'API"""
    return jsonify({
        'message': 'API de Détection de Chutes - Bienvenue! 🚀',
        'version': '1.0',
        'endpoints': {
            'POST /predict': 'Prédire à partir de données JSON',
            'POST /predict-file': 'Prédire à partir d\'un fichier .mat',
            'GET /health': 'Vérifier l\'état de l\'API'
        }
    })


@app.route('/health')
def health():
    """Vérifier l'état de l'API"""
    return jsonify({
        'status': 'healthy' if model and scaler else 'error',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prédire à partir de données JSON
    
    Format attendu:
    {
        "ax": [0.1, 0.2, ...],
        "ay": [0.1, 0.2, ...],
        "az": [0.1, 0.2, ...],
        "droll": [1.0, 1.1, ...],
        "dpitch": [0.5, 0.6, ...],
        "dyaw": [0.2, 0.3, ...]
    }
    """
    try:
        # Vérifier que le modèle est chargé
        if model is None or scaler is None:
            return jsonify({'error': 'Modèle non chargé'}), 500
        
        # Récupérer les données JSON
        data = request.get_json()
        
        # Vérifier que toutes les clés sont présentes
        required_keys = ['ax', 'ay', 'az', 'droll', 'dpitch', 'dyaw']
        if not all(key in data for key in required_keys):
            return jsonify({
                'error': 'Données manquantes',
                'required': required_keys
            }), 400
        
        # Convertir en arrays numpy
        sensor_data = {
            'ax': np.array(data['ax']).reshape(-1, 1),
            'ay': np.array(data['ay']).reshape(-1, 1),
            'az': np.array(data['az']).reshape(-1, 1),
            'droll': np.array(data['droll']).reshape(-1, 1),
            'dpitch': np.array(data['dpitch']).reshape(-1, 1),
            'dyaw': np.array(data['dyaw']).reshape(-1, 1)
        }
        
        # Extraire les features
        features = extract_features(sensor_data)
        
        # Prédire
        prediction, probabilities = predict_fall(features)
        
        return jsonify({
            'prediction': 'CHUTE' if prediction == 1 else 'NON-CHUTE',
            'prediction_code': prediction,
            'confidence': float(probabilities[prediction] * 100),
            'probabilities': {
                'non_chute': float(probabilities[0] * 100),
                'chute': float(probabilities[1] * 100)
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict-file', methods=['POST'])
def predict_file():
    """
    Prédire à partir d'un fichier .mat
    
    Envoyer le fichier avec la clé 'file' dans le formulaire
    """
    try:
        # Vérifier que le modèle est chargé
        if model is None or scaler is None:
            return jsonify({'error': 'Modèle non chargé'}), 500
        
        # Vérifier qu'un fichier est envoyé
        if 'file' not in request.files:
            return jsonify({'error': 'Aucun fichier envoyé'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'Nom de fichier vide'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Type de fichier non autorisé. Utilisez .mat'}), 400
        
        # Sauvegarder le fichier temporairement
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Lire le fichier .mat
        data = scipy.io.loadmat(filepath)
        
        # Extraire les features
        features = extract_features(data)
        
        # Prédire
        prediction, probabilities = predict_fall(features)
        
        # Supprimer le fichier temporaire
        os.remove(filepath)
        
        return jsonify({
            'filename': filename,
            'prediction': 'CHUTE' if prediction == 1 else 'NON-CHUTE',
            'prediction_code': prediction,
            'confidence': float(probabilities[prediction] * 100),
            'probabilities': {
                'non_chute': float(probabilities[0] * 100),
                'chute': float(probabilities[1] * 100)
            }
        })
    
    except Exception as e:
        # Nettoyer en cas d'erreur
        if 'filepath' in locals() and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Démarrage de l'API Flask - Détection de Chutes")
    print("="*60)
    print(f"📍 URL: http://127.0.0.1:5000")
    print(f"📚 Documentation: http://127.0.0.1:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)