# app/services/prediction_service.py

import tensorflow as tf
import numpy as np
from typing import Dict, List
from app.config import get_settings

settings = get_settings()

# Classes de maladies (PlantVillage Dataset)
DISEASE_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

class PredictionService:
    def __init__(self):
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Charger le modèle TensorFlow"""
        try:
            self.model = tf.keras.models.load_model(settings.model_path)
            print(f"✅ Modèle chargé depuis {settings.model_path}")
        except Exception as e:
            print(f"⚠️ Erreur lors du chargement du modèle : {e}")
            print("📝 Le modèle sera créé lors de l'entraînement")
            self.model = None
    
    def predict(self, image_array: np.ndarray) -> Dict:
        """
        Prédire la maladie à partir d'une image
        
        Args:
            image_array: Image preprocessed (1, 224, 224, 3)
        
        Returns:
            Dict avec la prédiction
        """
        if self.model is None:
            return {
                "error": "Model not loaded",
                "message": "Please train the model first"
            }
        
        # Prédiction
        predictions = self.model.predict(image_array, verbose=0)
        
        # Récupérer les top 3 prédictions
        top_indices = np.argsort(predictions[0])[-3:][::-1]
        
        results = []
        for idx in top_indices:
            disease_name = DISEASE_CLASSES[idx]
            confidence = float(predictions[0][idx])
            
            # Parser le nom de la maladie
            parts = disease_name.split("___")
            plant_name = parts[0].replace("_", " ")
            disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
            
            results.append({
                "plant": plant_name,
                "disease": disease,
                "confidence": round(confidence * 100, 2),
                "is_healthy": "healthy" in disease.lower()
            })
        
        return {
            "top_prediction": results[0],
            "alternative_predictions": results[1:],
            "all_classes": len(DISEASE_CLASSES)
        }

# Instance singleton
prediction_service = PredictionService()