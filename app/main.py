# app/main.py

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import logging
import os
from app.config import settings

# ============================================
# CONFIGURATION LOGGING
# ============================================
logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================
# INITIALISATION APP
# ============================================
app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="API de détection des maladies des plantes utilisant l'IA",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ============================================
# CORS
# ============================================
origins = settings.cors_origins.split(",") if settings.cors_origins != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# VARIABLES GLOBALES
# ============================================
MODEL = None
CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy',
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot',
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# ============================================
# CHARGEMENT DU MODÈLE
# ============================================
@app.on_event("startup")
async def startup_event():
    """Charger le modèle au démarrage"""
    global MODEL
    
    try:
        model_path = settings.model_path
        
        if not os.path.exists(model_path):
            logger.error(f"❌ Modèle non trouvé : {model_path}")
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        logger.info(f"📦 Chargement du modèle depuis {model_path}...")
        MODEL = keras.models.load_model(model_path)
        logger.info(f"✅ Modèle chargé avec succès - {len(CLASS_NAMES)} classes")
        
    except Exception as e:
        logger.error(f"❌ Erreur lors du chargement du modèle : {str(e)}")
        # Ne pas crash l'app, mais MODEL restera None
        pass

# ============================================
# HELPER FUNCTIONS
# ============================================
def parse_class_name(class_name: str) -> tuple:
    """
    Parser le nom de la classe
    Exemple: 'Tomato___Early_blight' -> ('Tomato', 'Early blight', False)
    """
    parts = class_name.split('___')
    plant = parts[0].replace('_', ' ')
    disease = parts[1].replace('_', ' ') if len(parts) > 1 else 'Unknown'
    is_healthy = 'healthy' in disease.lower()
    return plant, disease, is_healthy

# ============================================
# ROUTES
# ============================================

@app.get("/")
def root():
    """Route racine"""
    return {
        "message": settings.app_name,
        "version": settings.version,
        "status": "running",
        "model_loaded": MODEL is not None,
        "classes": len(CLASS_NAMES),
    }

@app.get("/api/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "classes": len(CLASS_NAMES),
        "version": settings.version,
    }

@app.get("/api/classes")
def get_classes():
    """Obtenir la liste des classes disponibles"""
    return {
        "classes": CLASS_NAMES,
        "total": len(CLASS_NAMES),
    }

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """
    Prédire la maladie d'une plante à partir d'une image
    """
    # Vérifier que le modèle est chargé
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    try:
        # Lire l'image
        logger.info(f"📸 Analyse de l'image : {file.filename}")
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Prétraiter l'image
        image = image.resize((224, 224))
        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        
        # Prédiction
        predictions = MODEL.predict(image_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx]) * 100
        
        # Top 3 prédictions
        top_3_idx = np.argsort(predictions[0])[-3:][::-1]
        
        # Parser la prédiction principale
        plant, disease, is_healthy = parse_class_name(CLASS_NAMES[predicted_class_idx])
        
        # Prédictions alternatives
        alternatives = []
        for idx in top_3_idx[1:]:  # Skip la première (déjà dans top_prediction)
            alt_plant, alt_disease, alt_healthy = parse_class_name(CLASS_NAMES[idx])
            alternatives.append({
                "plant": alt_plant,
                "disease": alt_disease,
                "confidence": round(float(predictions[0][idx]) * 100, 2),
                "is_healthy": alt_healthy,
            })
        
        logger.info(f"✅ Prédiction : {plant} - {disease} ({confidence:.2f}%)")
        
        return {
            "success": True,
            "filename": file.filename,
            "prediction": {
                "top_prediction": {
                    "plant": plant,
                    "disease": disease,
                    "confidence": round(confidence, 2),
                    "is_healthy": is_healthy,
                },
                "alternative_predictions": alternatives,
            },
        }
        
    except Exception as e:
        logger.error(f"❌ Erreur lors de la prédiction : {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

# ============================================
# EXCEPTION HANDLERS
# ============================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handler global pour les exceptions non gérées"""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "error": str(exc) if settings.debug else "An error occurred"
        },
    )

# ============================================
# POINT D'ENTRÉE
# ============================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )