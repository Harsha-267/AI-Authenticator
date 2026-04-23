import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import MobileNetV2

def build_deepfake_cnn(input_shape=(224, 224, 3)):
    # 1. Load the pre-trained MobileNetV2 model (without its final classification layers)
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    
    # 2. Freeze the base model so we don't destroy its pre-learned features
    base_model.trainable = False 
    
    # 3. Add our custom classification layers on top
    x = base_model.output
    
    # We name this layer so Grad-CAM can easily find the final convolutional features
    x = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='final_conv_layer')(x)
    
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    
    # Output Layer
    predictions = Dense(1, activation='sigmoid')(x)
    
    # 4. Combine into a new model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(optimizer='adam', 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    return model