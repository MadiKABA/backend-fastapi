# scripts/train_quick_model.py

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
import os

print("🚀 Entraînement rapide avec dataset de test\n")
print("=" * 60)

# ============================================
# CONFIGURATION
# ============================================
IMG_SIZE = 224
BATCH_SIZE = 16  # Petit batch pour petit dataset
EPOCHS = 5       # Peu d'epochs pour test rapide
DATASET_PATH = "./dataset/PlantVillage"

# Vérifier
if not os.path.exists(DATASET_PATH):
    print(f"❌ Dataset non trouvé : {DATASET_PATH}")
    print("📥 Exécute : python scripts/create_test_dataset.py")
    exit(1)

print(f"📂 Dataset : {DATASET_PATH}")

# ============================================
# CHARGER LE DATASET
# ============================================
print("\n📊 Chargement des données...")

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='int'
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='int'
)

class_names = train_ds.class_names
num_classes = len(class_names)

print(f"✅ {num_classes} classes chargées")
print(f"📋 Classes : {', '.join(class_names[:5])}...")

# ============================================
# OPTIMISER
# ============================================
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ============================================
# CRÉER LE MODÈLE
# ============================================
print("\n🧠 Construction du modèle (MobileNetV2)...")

base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = keras.Sequential([
    layers.Rescaling(1./255),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ============================================
# ENTRAÎNER
# ============================================
print("\n🎓 Entraînement en cours...\n")
print("=" * 60)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=1
)

print("\n" + "=" * 60)

# ============================================
# ÉVALUER
# ============================================
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"\n📊 Résultats finaux :")
print(f"   • Validation Loss     : {val_loss:.4f}")
print(f"   • Validation Accuracy : {val_acc*100:.2f}%")

# ============================================
# SAUVEGARDER
# ============================================
print("\n💾 Sauvegarde du modèle...")
os.makedirs("models", exist_ok=True)
model_path = "models/plant_disease_model.h5"
model.save(model_path)

file_size = os.path.getsize(model_path) / (1024*1024)
print(f"✅ Modèle sauvegardé : {model_path}")
print(f"📏 Taille : {file_size:.2f} MB")

# ============================================
# RÉSUMÉ
# ============================================
print("\n" + "=" * 60)
print("🎉 ENTRAÎNEMENT TERMINÉ !")
print("=" * 60)
print(f"📊 Classes           : {num_classes}")
print(f"🎯 Accuracy          : {val_acc*100:.2f}%")
print(f"💾 Modèle            : {model_path}")
print("=" * 60)
print("\n🚀 Prochaine étape : Tester l'API")
print("   uvicorn app.main:app --reload --port 8000")
print("=" * 60 + "\n")