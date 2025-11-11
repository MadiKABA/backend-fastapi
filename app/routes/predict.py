# app/routes/predict.py

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from app.services.prediction_service import prediction_service
from app.utils.image_utils import preprocess_image, validate_image
from app.config import get_settings

router = APIRouter(prefix="/api", tags=["Prediction"])
settings = get_settings()

@router.post("/predict")
async def predict_disease(
    file: UploadFile = File(..., description="Image de la plante à analyser")
):
    """
    Prédire la maladie d'une plante à partir d'une image
    
    - **file**: Image de la plante (JPG, PNG)
    
    Returns:
        - Prédiction avec la maladie détectée
        - Niveau de confiance
        - Prédictions alternatives
    """
    # Vérifier le type de fichier
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Le fichier doit être une image (JPG, PNG, etc.)"
        )
    
    try:
        # Lire l'image
        image_bytes = await file.read()
        
        # Valider l'image
        if not validate_image(image_bytes):
            raise HTTPException(
                status_code=400,
                detail="Fichier image invalide ou corrompu"
            )
        
        # Prétraiter l'image
        image_array = preprocess_image(
            image_bytes,
            target_size=(settings.image_size, settings.image_size)
        )
        
        # Prédiction
        result = prediction_service.predict(image_array)
        
        # Vérifier si le modèle est chargé
        if "error" in result:
            raise HTTPException(
                status_code=503,
                detail=result["message"]
            )
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "filename": file.filename,
                "prediction": result
            }
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction: {str(e)}"
        )

@router.get("/health")
async def health_check():
    """Health check de l'API"""
    model_loaded = prediction_service.model is not None
    
    return {
        "status": "ok" if model_loaded else "model_not_loaded",
        "model_loaded": model_loaded,
        "message": "API opérationnelle" if model_loaded else "Modèle non chargé"
    }

@router.get("/classes")
async def get_classes():
    """Récupérer la liste des classes de maladies"""
    from app.services.prediction_service import DISEASE_CLASSES
    
    # Parser les classes
    classes = []
    for class_name in DISEASE_CLASSES:
        parts = class_name.split("___")
        plant = parts[0].replace("_", " ")
        disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
        
        classes.append({
            "raw_name": class_name,
            "plant": plant,
            "disease": disease,
            "is_healthy": "healthy" in disease.lower()
        })
    
    return {
        "total": len(classes),
        "classes": classes
    }