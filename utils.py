import cv2
import numpy as np

# Load OpenCV's pre-trained Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def process_image(image_path, img_size=224):
    """Reads an image, detects the face, crops, and resizes."""
    img = cv2.imread(image_path)
    if img is None: return None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Process the first detected face
    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]
        face = cv2.resize(face, (img_size, img_size))
        # Convert BGR to RGB (OpenCV loads as BGR, but models prefer RGB)
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face / 255.0 # Normalize pixel values
        return face 
    
    # If no face is detected, resize and normalize the whole image
    img = cv2.resize(img, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img / 255.0