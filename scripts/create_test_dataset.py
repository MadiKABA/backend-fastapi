# scripts/create_test_dataset.py

import numpy as np
import os
from pathlib import Path
from PIL import Image

print("🎨 Création d'un mini dataset de test...\n")

# Classes de test (quelques maladies courantes)
classes = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___healthy",
    "Corn___Common_rust",
    "Corn___Northern_Leaf_Blight",
    "Corn___healthy",
    "Grape___Black_rot",
    "Grape___healthy",
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

# Créer la structure
dataset_dir = Path("dataset/PlantVillage")
dataset_dir.mkdir(parents=True, exist_ok=True)

print(f"📁 Création de {len(classes)} classes...\n")

total_images = 0

for class_name in classes:
    class_dir = dataset_dir / class_name
    class_dir.mkdir(exist_ok=True)
    
    print(f"   ✓ {class_name}")
    
    # Créer 30 images par classe
    for i in range(30):
        # Simuler des images réalistes
        if "healthy" in class_name.lower():
            # Images "saines" = plus vertes
            base = np.random.randint(40, 120, (224, 224, 3), dtype=np.uint8)
            base[:, :, 1] = np.random.randint(120, 200, (224, 224))  # Plus de vert
            base[:, :, 0] = np.random.randint(30, 100, (224, 224))   # Moins de rouge
        else:
            # Images "malades" = plus de rouge/brun
            base = np.random.randint(40, 120, (224, 224, 3), dtype=np.uint8)
            base[:, :, 0] = np.random.randint(100, 180, (224, 224))  # Plus de rouge
            base[:, :, 1] = np.random.randint(60, 120, (224, 224))   # Moins de vert
            
            # Ajouter des "taches" aléatoires (simuler maladie)
            for _ in range(np.random.randint(5, 15)):
                x = np.random.randint(0, 200)
                y = np.random.randint(0, 200)
                size = np.random.randint(10, 30)
                base[y:y+size, x:x+size, 0] = 150  # Taches rouges
        
        # Ajouter du bruit pour rendre plus réaliste
        noise = np.random.randint(-20, 20, (224, 224, 3), dtype=np.int16)
        img_array = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Sauvegarder
        img = Image.fromarray(img_array)
        img.save(class_dir / f"sample_{i:03d}.jpg")
        total_images += 1

print(f"\n✅ Dataset de test créé avec succès !")
print(f"📊 {len(classes)} classes")
print(f"🖼️  {total_images} images ({30} par classe)")
print(f"📁 Emplacement : {dataset_dir.absolute()}")
print("\n⚠️  Note : Images synthétiques pour tests - Télécharge le vrai dataset pour la production")