"""
Configuration settings for Lung Cancer AI System
"""

# ======================
# IMAGE SETTINGS
# ======================
IMG_SIZE = (224, 224)  # Target image size (height, width)
SUPPORTED_FORMATS = ['jpg', 'jpeg', 'png', 'dcm']  # Supported file formats
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB in bytes

# ======================
# TRAINING SETTINGS
# ======================
BATCH_SIZE = 32
EPOCHS = 10
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# ======================
# MODEL SETTINGS
# ======================
CT_MODEL_PATH = './models/lung_cancer_cnn.h5'
HISTO_MODEL_PATH = './models/histopathology_cnn.h5'

CT_CLASS_NAMES = ['benign', 'malignant', 'normal']
HISTO_CLASS_NAMES = ['adenocarcinoma', 'large_cell_carcinoma', 'squamous_cell_carcinoma', 'normal']

# ======================
# FLASK SERVER SETTINGS
# ======================
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 5000
FLASK_DEBUG = True
TEMP_UPLOAD_DIR = './temp_uploads'
MODELS_DIR = './models'
DATASETS_DIR = './datasets'

# ======================
# SEVERITY THRESHOLDS
# ======================
SEVERITY_HIGH_THRESHOLD = 0.7
SEVERITY_MEDIUM_THRESHOLD = 0.5

# ======================
# CORS SETTINGS
# ======================
CORS_ORIGINS = ['*']  # Allow all origins. Restrict in production!

# ======================
# LOGGING
# ======================
LOG_LEVEL = 'INFO'
LOG_FILE = './logs/app.log'
