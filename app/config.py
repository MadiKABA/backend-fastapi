# app/config.py

import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # App
    app_name: str = "Plant Disease Detection API"
    version: str = "1.0.0"
    debug: bool = False
    
    # CORS
    cors_origins: str = "*"  # En prod, mettre les vrais domaines
    
    # Model
    model_path: str = os.getenv("MODEL_PATH", "./models/plant_disease_model.h5")
    
    # Server
    host: str = "0.0.0.0"
    port: int = int(os.getenv("PORT", 8000))
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()