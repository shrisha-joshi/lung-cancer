"""
Train Lung Cancer Detection Models - Optimized Version
Uses real downloaded datasets to train both models
"""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import time

# Configuration
MODELS_DIR = './models'
HISTO_DATA_DIR = './datasets/histo_data'
CT_DATA_DIR = './datasets/ct_data'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

os.makedirs(MODELS_DIR, exist_ok=True)

print("\n" + "="*80)
print("🧠 LUNG CANCER DETECTION MODEL TRAINING")
print("="*80)
print(f"\n📊 Configuration:")
print(f"   Image Size: {IMG_SIZE}")
print(f"   Batch Size: {BATCH_SIZE}")
print(f"   Epochs: {EPOCHS}")
print(f"   Models Directory: {MODELS_DIR}")

# ============================================================================
# STEP 1: VERIFY DATASETS
# ============================================================================
print("\n[STEP 1/3] Verifying datasets...")
print("-" * 80)

def count_images(path, extensions=('.jpg', '.jpeg', '.png', '.dcm')):
    """Count images in directory"""
    count = 0
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.lower().endswith(extensions):
                count += 1
    return count

histo_count = count_images(HISTO_DATA_DIR)
ct_count = count_images(CT_DATA_DIR)

print(f"✅ Histopathology images: {histo_count}")
print(f"✅ CT scan images: {ct_count}")
print(f"✅ Total images: {histo_count + ct_count}")

if histo_count == 0:
    print("❌ No histopathology images found!")
if ct_count == 0:
    print("❌ No CT scan images found!")

# ============================================================================
# STEP 2: TRAIN HISTOPATHOLOGY MODEL
# ============================================================================
print("\n[STEP 2/3] Training Histopathology Model")
print("-" * 80)
print(f"📁 Dataset: {HISTO_DATA_DIR}")
print(f"📊 Images: {histo_count}")

try:
    print("\n🔄 Loading dataset...")
    AUTOTUNE = tf.data.AUTOTUNE
    normalizer = layers.Rescaling(1./255)
    
    # Load training and validation datasets
    train_ds = keras.utils.image_dataset_from_directory(
        HISTO_DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )
    
    val_ds = keras.utils.image_dataset_from_directory(
        HISTO_DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )
    
    class_names = train_ds.class_names
    num_classes = len(class_names)
    
    print(f"✅ Classes: {class_names} ({num_classes} total)")
    print(f"✅ Training samples: {train_ds.cardinality().numpy() * BATCH_SIZE}")
    print(f"✅ Validation samples: {val_ds.cardinality().numpy() * BATCH_SIZE}")
    
    # Preprocess data
    print("\n🔄 Preprocessing data...")
    train_ds = train_ds.map(lambda x, y: (normalizer(x), y), num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    
    val_ds = val_ds.map(lambda x, y: (normalizer(x), y), num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    
    # Compute class weights for imbalanced data
    print("🔄 Computing class weights...")
    all_labels = []
    for _, labels in train_ds.unbatch().batch(1000):
        all_labels.extend(labels.numpy())
    all_labels = np.array(all_labels)
    
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(all_labels),
        y=all_labels
    )
    class_weights_dict = dict(enumerate(class_weights))
    print(f"✅ Class weights: {class_weights_dict}")
    
    # Build model
    print("\n🏗️  Building model...")
    model = models.Sequential([
        layers.Input(shape=IMG_SIZE + (3,)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"\n📊 Model Summary:")
    model.summary()
    
    # Train model
    print(f"\n⏳ Training for {EPOCHS} epochs...")
    print("   This may take 30-60 minutes...\n")
    
    start_time = time.time()
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weights_dict,
        verbose=1
    )
    
    training_time = time.time() - start_time
    print(f"\n✅ Training completed in {training_time/60:.1f} minutes")
    
    # Evaluate model
    print("\n📈 Evaluating model...")
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"   Validation Accuracy: {val_acc*100:.2f}%")
    print(f"   Validation Loss: {val_loss:.4f}")
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'histopathology_cnn.h5')
    model.save(model_path)
    print(f"\n💾 Model saved: {model_path}")
    
except Exception as e:
    print(f"\n❌ Error training histopathology model: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# STEP 3: TRAIN CT SCAN MODEL
# ============================================================================
print("\n[STEP 3/3] Training CT Scan Model")
print("-" * 80)
print(f"📁 Dataset: {CT_DATA_DIR}")
print(f"📊 Images: {ct_count}")

try:
    print("\n🔄 Loading dataset...")
    AUTOTUNE = tf.data.AUTOTUNE
    normalizer = layers.Rescaling(1./255)
    
    # Find the actual data subdirectory
    ct_actual_dir = CT_DATA_DIR
    for root, dirs, files in os.walk(CT_DATA_DIR):
        image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if image_files:
            ct_actual_dir = root
            break
    
    print(f"📂 Using directory: {ct_actual_dir}")
    
    # Load training and validation datasets
    train_ds = keras.utils.image_dataset_from_directory(
        ct_actual_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )
    
    val_ds = keras.utils.image_dataset_from_directory(
        ct_actual_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )
    
    class_names = train_ds.class_names
    num_classes = len(class_names)
    
    print(f"✅ Classes: {class_names} ({num_classes} total)")
    print(f"✅ Training samples: {train_ds.cardinality().numpy() * BATCH_SIZE}")
    print(f"✅ Validation samples: {val_ds.cardinality().numpy() * BATCH_SIZE}")
    
    # Preprocess data
    print("\n🔄 Preprocessing data...")
    train_ds = train_ds.map(lambda x, y: (normalizer(x), y), num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    
    val_ds = val_ds.map(lambda x, y: (normalizer(x), y), num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    
    # Compute class weights
    print("🔄 Computing class weights...")
    all_labels = []
    for _, labels in train_ds.unbatch().batch(1000):
        all_labels.extend(labels.numpy())
    all_labels = np.array(all_labels)
    
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(all_labels),
        y=all_labels
    )
    class_weights_dict = dict(enumerate(class_weights))
    print(f"✅ Class weights: {class_weights_dict}")
    
    # Build model
    print("\n🏗️  Building model...")
    model = models.Sequential([
        layers.Input(shape=IMG_SIZE + (3,)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"\n📊 Model Summary:")
    model.summary()
    
    # Train model
    print(f"\n⏳ Training for {EPOCHS} epochs...")
    print("   This may take 30-60 minutes...\n")
    
    start_time = time.time()
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weights_dict,
        verbose=1
    )
    
    training_time = time.time() - start_time
    print(f"\n✅ Training completed in {training_time/60:.1f} minutes")
    
    # Evaluate model
    print("\n📈 Evaluating model...")
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"   Validation Accuracy: {val_acc*100:.2f}%")
    print(f"   Validation Loss: {val_loss:.4f}")
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'lung_cancer_cnn.h5')
    model.save(model_path)
    print(f"\n💾 Model saved: {model_path}")
    
except Exception as e:
    print(f"\n❌ Error training CT model: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("✅ TRAINING COMPLETE!")
print("="*80)

# Check which models were saved
models_saved = []
if os.path.exists(os.path.join(MODELS_DIR, 'histopathology_cnn.h5')):
    models_saved.append('✅ histopathology_cnn.h5')
if os.path.exists(os.path.join(MODELS_DIR, 'lung_cancer_cnn.h5')):
    models_saved.append('✅ lung_cancer_cnn.h5')

print("\n📁 Models saved in: ./models/")
for model in models_saved:
    print(f"   {model}")

print("\n🚀 Next steps:")
print("   1. Restart Flask server: python app.py")
print("   2. Open frontend: doctor_report.html")
print("   3. Test with real medical images")

print("\n" + "="*80 + "\n")
