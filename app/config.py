# app/config.py

import os

class Settings:
    """Configuration de l'application"""
    
    # App Info
    app_name: str = "Plant Disease Detection API"
    version: str = "1.0.0"
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"
    
    # CORS
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")
    
    # Model
    model_path: str = os.getenv("MODEL_PATH", "./models/plant_disease_model.h5")
    
    # Server (pour référence, mais pas utilisé par uvicorn directement)
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))

# Instance globale
settings = Settings()