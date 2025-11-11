# app/utils/image_utils.py

import io
import numpy as np
from PIL import Image
from typing import Tuple

def preprocess_image(
    image_bytes: bytes,
    target_size: Tuple[int, int] = (224, 224)
) -> np.ndarray:
    """
    Prétraiter une image pour le modèle
    
    Args:
        image_bytes: Image en bytes
        target_size: Taille cible (width, height)
    
    Returns:
        Image preprocessed en numpy array
    """
    # Ouvrir l'image
    image = Image.open(io.BytesIO(image_bytes))
    
    # Convertir en RGB (au cas où c'est RGBA ou autre)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Redimensionner
    image = image.resize(target_size, Image.Resampling.LANCZOS)
    
    # Convertir en array numpy
    img_array = np.array(image)
    
    # Normaliser les pixels [0, 255] -> [0, 1]
    img_array = img_array.astype(np.float32) / 255.0
    
    # Ajouter dimension batch
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def validate_image(image_bytes: bytes) -> bool:
    """
    Valider qu'un fichier est bien une image
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()
        return True
    except Exception:
        return False