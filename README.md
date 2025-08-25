# DeepScan Pro - Advanced AI Deepfake Detection System

A state-of-the-art deep learning system for detecting deepfake images and videos, featuring a modern web interface and GPU-accelerated training.

**Available in:** [English](README.md) | [العربية](README_AR.md)

## Features

- **Advanced AI Model**: EfficientNet-B4 based deepfake detection with custom architecture
- **Real-time Detection**: Instant analysis of uploaded images and videos
- **Modern Web UI**: Beautiful, responsive interface with real-time feedback
- **GPU Acceleration**: CUDA support for fast training and inference
- **Multi-format Support**: Handles images (JPG, PNG) and videos (MP4, AVI, MOV)
- **Face Detection**: Automatic face cropping and analysis using OpenCV
- **API Endpoints**: RESTful API for integration with other systems

## Screenshots

### Web Application Interface
![Web Application](image.png)

### Training Analysis
![Training Analysis](Figure_2.png)

## Architecture

### Frontend
- **HTML5/CSS3**: Modern, responsive design with glass morphism effects
- **JavaScript**: Interactive UI with drag-and-drop file upload
- **Three.js**: 3D animated background
- **Tailwind CSS**: Utility-first CSS framework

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

## Project Structure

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

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM
- 10GB+ free disk space

### Setup
```bash
# Clone the repository
git clone https://github.com/3aboshe/Deepfake-Detector.git
cd Deepfake-Detector

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Quick Start

### Web Interface
```bash
# Start the server
python app.py

# Open browser to http://localhost:5000
# Upload images/videos for analysis
```

### API Endpoints
```bash
# Health check
curl http://localhost:5000/api/health

# File upload detection
curl -X POST -F "file=@image.jpg" http://localhost:5000/api/detect

# Model information
curl http://localhost:5000/api/model_info
```

## Training Your Own Model

### Dataset Structure
```
Dataset/
├── Train/Real/     # Real images/videos
├── Train/Fake/     # Fake images/videos
├── Validation/Real/
├── Validation/Fake/
├── Test/Real/
└── Test/Fake/
```

### Start Training
```bash
# Basic training
python train_deepfake_detector.py

# GPU training (recommended)
python train_deepfake_detector.py --gpu

# Custom parameters
python train_deepfake_detector.py --epochs 100 --batch-size 32 --lr 0.00001
```

## Download Trained Models

For accurate results, download the trained models:

**LimeWire Download:** [https://limewire.com/d/uj58x#FCxcbYWbN5](https://limewire.com/d/uj58x#FCxcbYWbN5)

After downloading, place the model files in the `models/` folder:
- `best_model.pth` - Best performing model
- `final_model.pth` - Final trained model

## Configuration

Edit `config.json` to customize:
- Training parameters (epochs, batch size, learning rate)
- Model architecture (dropout rates, layer sizes)
- Data augmentation settings
- Hardware settings

## Performance

- **Accuracy**: 85-95% on standard datasets
- **Speed**: Real-time inference (< 1 second)
- **Robustness**: Handles various image qualities and formats
- **Scalability**: GPU acceleration for batch processing

## Troubleshooting

### Common Issues
1. **CUDA Out of Memory**: Reduce batch size in config.json
2. **Face Detection Fails**: Check OpenCV installation and image quality
3. **Training Doesn't Converge**: Reduce learning rate, check data quality
4. **API Server Won't Start**: Check port availability and Flask installation

### Performance Tips
- Use `--gpu` flag for faster training
- Increase batch size if memory allows
- Enable data augmentation for better generalization

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License.

## Support

For questions and support:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the configuration options

---

**DeepScan Pro** - Protecting digital integrity through AI-powered deepfake detection.
