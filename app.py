from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
import os
import time
import cv2
from utils import process_image  # Keep your existing image processor

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load your highly accurate model
model = tf.keras.models.load_model('models/deepfake_detector.keras')

# Helper function to extract and process video frames
def process_video(video_path, num_frames=15):
    """Extracts evenly spaced frames from a video for the model to analyze."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        return None
        
    # Calculate how many frames to skip to get 'num_frames' evenly spaced across the video
    skip_frames = max(int(total_frames / num_frames), 1)

    for i in range(num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * skip_frames)
        ret, frame = cap.read()
        if not ret:
            break
            
        # OpenCV loads as BGR, we need RGB for our model
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (224, 224))
        frame = frame / 255.0  # Normalize to 0-1
        frames.append(frame)
        
    cap.release()
    return np.array(frames)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    filename = str(int(time.time())) + "_" + file.filename.replace(" ", "_")
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    
    # Determine if it's a video or image
    is_video = filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
    
    if is_video:
        # Analyze Video
        processed_frames = process_video(filepath)
        if processed_frames is None or len(processed_frames) == 0:
            return jsonify({'error': 'Failed to process video frames'})
            
        # Predict on all frames at once
        predictions = model.predict(processed_frames)
        
        # Average the prediction score across all frames
        final_prediction = np.mean(predictions)
        media_type = 'video'
        
    else:
        # Analyze Single Image
        processed_img = process_image(filepath)
        if processed_img is None:
            return jsonify({'error': 'Failed to process image'})
            
        processed_img_batch = np.expand_dims(processed_img, axis=0)
        final_prediction = model.predict(processed_img_batch)[0][0]
        media_type = 'image'

    # Format the results
    confidence = float(final_prediction) if final_prediction > 0.5 else float(1 - final_prediction)
    result = "Real" if final_prediction > 0.5 else "Fake"

    return jsonify({
        'result': result,
        'confidence': f"{confidence * 100:.2f}%",
        'media_url': '/' + filepath,
        'media_type': media_type
    })

if __name__ == '__main__':
    app.run(debug=True)