#!/usr/bin/env python3
"""
Deepfake Detection API Server
Provides real-time inference for deepfake detection
Updated to load trained models from models/ folder
"""

import os
import json
import logging
import base64
from io import BytesIO
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
import cv2
from PIL import Image
from werkzeug.utils import secure_filename
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'mp4', 'avi', 'mov'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

class DeepfakeDetector:
    """Deepfake detection model for inference"""
    
    def __init__(self, model_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize model
        self.model = self._create_model()
        self.model.to(self.device)
        
        # Try to load trained weights
        if model_path is None:
            # Look for trained models in models/ folder
            model_path = self._find_best_model()
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
            logger.info(f"✅ Trained model loaded from {model_path}")
        else:
            logger.warning("⚠️  No trained model found. Using untrained model for inference.")
        
        # Initialize face detection (using OpenCV for consistency with training)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Image preprocessing (matching training script exactly)
        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.model.eval()
    
    def _find_best_model(self) -> str:
        """Find the best available trained model"""
        models_dir = Path("models")
        if not models_dir.exists():
            return None
        
        # Priority order: final_model > best_model > any other .pth file
        model_files = []
        
        # Look for final_model.pth first
        final_model = models_dir / "final_model.pth"
        if final_model.exists():
            return str(final_model)
        
        # Look for best_model.pth
        best_model = models_dir / "best_model.pth"
        if best_model.exists():
            return str(best_model)
        
        # Look for any other .pth file
        for model_file in models_dir.glob("*.pth"):
            model_files.append(str(model_file))
        
        if model_files:
            return model_files[0]  # Return first found
        
        return None
    
    def _create_model(self) -> nn.Module:
        """Create the deepfake detection model"""
        # Use EfficientNet-B4 as backbone
        backbone = models.efficientnet_b4(pretrained=True)
        
        # Freeze backbone layers
        for param in backbone.parameters():
            param.requires_grad = False
        
        # Custom classifier head
        classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(1792, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)  # 2 classes: Real/Fake
        )
        
        backbone.classifier = classifier
        return backbone
    
    def load_model(self, model_path: str):
        """Load trained model weights"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            logger.info(f"Model loaded successfully from {model_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.warning("Continuing with untrained model")
    
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image for model input"""
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply transformations
        tensor = self.transform(image)
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor
    
    def detect_faces(self, image: np.ndarray) -> list:
        """Detect faces in the image"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        return faces
    
    def predict(self, image: Image.Image) -> Tuple[str, float]:
        """Predict if image is real or fake"""
        try:
            # Preprocess image
            tensor = self.preprocess_image(image)
            tensor = tensor.to(self.device)
            
            # Get prediction
            with torch.no_grad():
                outputs = self.model(tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                # Convert to numpy
                confidence = confidence.cpu().numpy()[0]
                predicted = predicted.cpu().numpy()[0]
                
                # Map prediction to label
                result = "FAKE" if predicted == 1 else "REAL"
                confidence_percent = confidence * 100
                
                return result, confidence_percent
                
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return "ERROR", 0.0

# Initialize detector
detector = DeepfakeDetector()

@app.route('/')
def index():
    """Serve the main web interface"""
    return send_file('index.html')

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Deepfake Detector API',
        'version': '1.0.0'
    })

@app.route('/api/model_info')
def model_info():
    """Get model information"""
    return jsonify({
        'status': 'loaded' if detector.model is not None else 'not_loaded',
        'device': str(detector.device),
        'model_type': 'EfficientNet-B4',
        'input_size': '224x224',
        'output_classes': 2
    })

@app.route('/api/detect', methods=['POST'])
def detect_file():
    """Detect deepfake from uploaded file"""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file extension
        if not file.filename.lower().endswith(tuple('.' + ext for ext in ALLOWED_EXTENSIONS)):
            return jsonify({'error': 'File type not supported'}), 400
        
        # Save file temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        start_time = time.time()
        
        try:
            # Process image
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.gif')):
                image = Image.open(filepath)
                
                # Detect faces
                image_array = np.array(image)
                faces = detector.detect_faces(image_array)
                
                if len(faces) == 0:
                    return jsonify({
                        'error': 'No faces detected in the image',
                        'result': 'UNKNOWN',
                        'confidence': 0.0
                    }), 400
                
                # Get prediction
                result, confidence = detector.predict(image)
                
                processing_time = time.time() - start_time
                
                # Clean up
                os.remove(filepath)
                
                return jsonify({
                    'result': result,
                    'confidence': confidence,
                    'processing_time': round(processing_time, 3),
                    'faces_detected': len(faces),
                    'filename': filename
                })
            
            # Process video (basic implementation)
            elif filename.lower().endswith(('.mp4', '.avi', '.mov')):
                # For now, just return a placeholder
                # In a full implementation, you'd extract frames and analyze them
                os.remove(filepath)
                return jsonify({
                    'result': 'VIDEO_ANALYSIS_NOT_IMPLEMENTED',
                    'confidence': 0.0,
                    'processing_time': 0.0,
                    'message': 'Video analysis not yet implemented'
                })
            
            else:
                os.remove(filepath)
                return jsonify({'error': 'Unsupported file type'}), 400
                
        except Exception as e:
            # Clean up on error
            if os.path.exists(filepath):
                os.remove(filepath)
            raise e
            
    except Exception as e:
        logger.error(f"Error processing file: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/detect_base64', methods=['POST'])
def detect_base64():
    """Detect deepfake from base64 encoded image"""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Parse base64 data
        image_data = data['image']
        if image_data.startswith('data:image/'):
            # Remove data URL prefix
            image_data = image_data.split(',')[1]
        
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        
        start_time = time.time()
        
        # Detect faces
        image_array = np.array(image)
        faces = detector.detect_faces(image_array)
        
        if len(faces) == 0:
            return jsonify({
                'error': 'No faces detected in the image',
                'result': 'UNKNOWN',
                'confidence': 0.0
            }), 400
        
        # Get prediction
        result, confidence = detector.predict(image)
        
        processing_time = time.time() - start_time
        
        return jsonify({
            'result': result,
            'confidence': confidence,
            'processing_time': round(processing_time, 3),
            'faces_detected': len(faces)
        })
        
    except Exception as e:
        logger.error(f"Error processing base64 image: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    import time
    print("🚀 Starting Deepfake Detector API Server...")
    print("🌐 Web interface available at: http://localhost:5000")
    print("📱 API endpoints available at: http://localhost:5000/api/")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=False)
