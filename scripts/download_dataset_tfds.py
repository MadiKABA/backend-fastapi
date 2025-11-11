# scripts/download_dataset_tfds.py

import tensorflow_datasets as tfds
import os

print("📥 Téléchargement avec TensorFlow Datasets...")

# Télécharger PlantVillage via TFDS
dataset, info = tfds.load(
    'plant_village',
    split=['train'],
    with_info=True,
    as_supervised=True,
    data_dir='./dataset'
)

print(f"✅ Dataset téléchargé !")
print(f"📊 Nombre de classes : {info.features['label'].num_classes}")
print(f"📁 Emplacement : ./dataset/")

# Sauvegarder les images par classe
import tensorflow as tf
from pathlib import Path

output_dir = Path("dataset/PlantVillage")
output_dir.mkdir(parents=True, exist_ok=True)

print("\n📂 Organisation des images par classe...")

for i, (image, label) in enumerate(dataset[0].take(1000)):  # Limité pour test
    class_name = info.features['label'].int2str(label.numpy())
    class_dir = output_dir / class_name
    class_dir.mkdir(exist_ok=True)
    
    # Sauvegarder l'image
    image_path = class_dir / f"image_{i}.jpg"
    tf.keras.preprocessing.image.save_img(image_path, image.numpy())
    
    if i % 100 == 0:
        print(f"   Traité : {i} images...")

print("✅ Organisation terminée !")