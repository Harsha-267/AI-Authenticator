import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_deepfake_cnn
from tqdm.keras import TqdmCallback
from PIL import ImageFile, Image

# --- SAFETY FIXES ---
# 1. Ignore corrupted/cut-off images during download
ImageFile.LOAD_TRUNCATED_IMAGES = True

# 2. Ignore the size limit for massive images (Prevents freezing)
Image.MAX_IMAGE_PIXELS = None

# Ensure the models directory exists
os.makedirs('models', exist_ok=True)

# --- AUTOMATIC DATA SPLITTING ---
# We tell Keras to automatically hold back 20% of the images for Validation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    horizontal_flip=True,
    validation_split=0.2  # Sets aside 20%
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2  # Matches the 20% rule above
)

# --- LOAD DATA DIRECTLY FROM THE MAIN FOLDER ---
print("Loading datasets...")
train_generator = train_datagen.flow_from_directory(
    'My_Dataset',  # Point straight to your main folder
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='training'  # Grabs the 80%
)

val_generator = val_datagen.flow_from_directory(
    'My_Dataset',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation' # Grabs the 20%
)

# --- BUILD AND TRAIN ---
model = build_deepfake_cnn()

print("\nStarting training...")
history = model.fit(
    train_generator,
    epochs=15, 
    validation_data=val_generator,
    verbose=0, # Turns off the messy default bar
    callbacks=[TqdmCallback(verbose=1)] # Turns on the clean single-line bar
)

# --- SAVE ---
model.save('models/deepfake_detector.keras')
print("\nModel successfully saved to models/deepfake_detector.keras")