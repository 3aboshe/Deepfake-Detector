# DeepScan Pro - Advanced AI Deepfake Detection System

A state-of-the-art deep learning system for detecting deepfake images and videos, featuring a modern web interface and GPU-accelerated training.

## 🚀 Features

- **Advanced AI Model**: EfficientNet-B4 based deepfake detection with custom architecture
- **Real-time Detection**: Instant analysis of uploaded images and videos
- **Modern Web UI**: Beautiful, responsive interface with real-time feedback
- **GPU Acceleration**: CUDA support for fast training and inference
- **Multi-format Support**: Handles images (JPG, PNG) and videos (MP4, AVI, MOV)
- **Face Detection**: Automatic face cropping and analysis using OpenCV
- **Detailed Analysis**: Comprehensive breakdown of detection results
- **API Endpoints**: RESTful API for integration with other systems

## 🏗️ Architecture

### Frontend
- **HTML5/CSS3**: Modern, responsive design with glass morphism effects
- **JavaScript**: Interactive UI with drag-and-drop file upload
- **Three.js**: 3D animated background
- **Tailwind CSS**: Utility-first CSS framework
- **Font Awesome**: Professional icons

### Backend
- **Flask**: Lightweight web framework for API
- **PyTorch**: Deep learning framework for model training and inference
- **OpenCV**: Computer vision operations
- **NumPy/SciPy**: Numerical computing

### AI Model
- **Backbone**: EfficientNet-B4 (pretrained on ImageNet)
- **Custom Head**: Multi-layer classifier with dropout for regularization
- **Input Size**: 224x224 pixels
- **Output**: Binary classification (Real/Fake)
- **Training**: Transfer learning with data augmentation

## 📁 Project Structure

```
Deepfake-Detector/
├── index.html                 # Enhanced web interface
├── app.py                     # Flask API server
├── train_deepfake_detector.py # AI model training script
├── requirements.txt           # Python dependencies
├── config.json               # Training configuration
├── training_config.json      # Additional training settings
├── README.md                 # This file
├── models/                   # Models folder (download models from link)
│   └── README.md            # Download instructions
└── uploads/                  # Upload folder (created automatically)
```

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM
- 10GB+ free disk space

### 1. Clone the Repository

```bash
git clone https://github.com/3aboshe/Deepfake-Detector.git
cd Deepfake-Detector
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## 🚀 Quick Start

### Option 1: Web Interface (Recommended)

1. **Start the Flask server:**
   ```bash
   python app.py
   ```

2. **Open your browser:**
   Navigate to `http://localhost:5000`

3. **Upload media:**
   - Drag and drop images/videos
   - Click to browse files
   - Supported formats: JPG, PNG, MP4, AVI, MOV

4. **View results:**
   - Real-time analysis
   - Detailed breakdown
   - Confidence scores

### Option 2: API Endpoints

#### Health Check
```bash
curl http://localhost:5000/api/health
```

#### File Upload Detection
```bash
curl -X POST -F "file=@image.jpg" http://localhost:5000/api/detect
```

#### Base64 Image Detection
```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"image":"data:image/jpeg;base64,/9j/4AAQ..."}' \
  http://localhost:5000/api/detect_base64
```

#### Model Information
```bash
curl http://localhost:5000/api/model_info
```

## 🎯 Training Your Own Model

### 1. Prepare Your Dataset

Create the following folder structure:
```
Dataset/
├── Train/
│   ├── Real/
│   │   └── (your real images/videos)
│   └── Fake/
│       └── (your fake images/videos)
├── Validation/
│   ├── Real/
│   │   └── (your real images/videos)
│   └── Fake/
│       └── (your fake images/videos)
└── Test/
    ├── Real/
    │   └── (your real images/videos)
    └── Fake/
        └── (your fake images/videos)
```

### 2. Start Training

```bash
# Basic training
python train_deepfake_detector.py

# Custom parameters
python train_deepfake_detector.py --epochs 100 --batch-size 32 --lr 0.00001

# GPU training (recommended)
python train_deepfake_detector.py --gpu
```

### 3. Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 50 | Number of training epochs |
| `--batch-size` | 16 | Batch size for training |
| `--lr` | 1e-4 | Learning rate |
| `--gpu` | False | Force GPU usage |

### 4. Monitor Training

- **Logs**: Check `training.log` for detailed progress
- **Checkpoints**: Saved every 10 epochs
- **Best Model**: Automatically saved as `best_model.pth`
- **Visualization**: Training history plots saved as `training_history.png`

## 🔧 Configuration

Edit `config.json` to customize:

- **Training parameters**: Epochs, batch size, learning rate
- **Model architecture**: Dropout rates, layer sizes
- **Data augmentation**: Flip, rotation, color jitter
- **Hardware settings**: GPU usage, mixed precision

## 📊 Model Performance

The system achieves:
- **Accuracy**: 85-95% on standard datasets
- **Speed**: Real-time inference (< 1 second)
- **Robustness**: Handles various image qualities and formats
- **Scalability**: GPU acceleration for batch processing

## 🎨 Customization

### UI Customization
- Modify `index.html` for layout changes
- Update CSS variables in the `<style>` section
- Customize animations and effects

### Model Customization
- Edit `DeepfakeDetector` class in `train_deepfake_detector.py`
- Modify architecture in `_create_model()` method
- Adjust preprocessing in `preprocess_image()` method

### API Customization
- Add new endpoints in `app.py`
- Modify response format in detection methods
- Add authentication and rate limiting

## 🚨 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in `config.json`
   - Use smaller model architecture
   - Enable gradient checkpointing

2. **Face Detection Fails**
   - Ensure OpenCV is properly installed
   - Check image quality and face visibility
   - Adjust detection confidence threshold

3. **Training Doesn't Converge**
   - Reduce learning rate
   - Increase patience for early stopping
   - Check data quality and labels

4. **API Server Won't Start**
   - Check port availability
   - Verify Flask installation
   - Check file permissions

### Performance Tips

- **GPU Training**: Always use `--gpu` flag for faster training
- **Batch Size**: Increase batch size if memory allows
- **Data Augmentation**: Enable for better generalization
- **Mixed Precision**: Use for faster training on modern GPUs

## 🔒 Security Considerations

- **File Upload**: Implement file size and type validation
- **API Security**: Add authentication for production use
- **Model Security**: Protect trained models from unauthorized access
- **Input Validation**: Sanitize all user inputs

## 📈 Future Enhancements

- **Multi-modal Analysis**: Audio-visual deepfake detection
- **Real-time Video**: Frame-by-frame analysis
- **Ensemble Models**: Multiple model voting
- **Mobile App**: iOS/Android applications
- **Cloud Deployment**: AWS/Azure integration

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **PyTorch Team**: Deep learning framework
- **OpenCV**: Computer vision library
- **EfficientNet**: Model architecture
- **Flask**: Web framework

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the configuration options

---

**DeepScan Pro** - Protecting digital integrity through AI-powered deepfake detection.

## 🚀 Quick Demo

After installation, you can test the system with:

1. **Start the server:**
   ```bash
   python app.py
   ```

2. **Open browser to:** `http://localhost:5000`

3. **Upload any image** to test the deepfake detection

4. **View real-time results** with confidence scores

## 📥 Download Trained Models

For accurate results, download the trained models:

**LimeWire Download:** [https://limewire.com/d/uj58x#FCxcbYWbN5](https://limewire.com/d/uj58x#FCxcbYWbN5)

After downloading, place the model files in the `models/` folder:
- `best_model.pth` - Best performing model
- `final_model.pth` - Final trained model

The system will work without these models but with reduced accuracy. For best results, download and place the trained models in the `models/` folder.
