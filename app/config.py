# app/config.py

import os

class Settings:
    # App
    APP_NAME = "Plant Disease Detection API"
    VERSION = "1.0.0"
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    # CORS
    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")
    
    # Model
    MODEL_PATH = os.getenv("MODEL_PATH", "./models/plant_disease_model.h5")
    
    # Server
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))

settings = Settings()