#!/usr/bin/env python3
"""
Deepfake Detection AI Training Script - ULTRA FAST VIDEO-ONLY GPU TRAINING
Optimized for maximum training speed with video-only processing
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

# Force GPU usage for ALL operations - NO CPU fallback
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow CPU warnings
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # Force synchronous GPU operations

# Add memory optimization environment variables
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # Allow asynchronous operations for better memory management

# Check CUDA availability immediately
import torch
if not torch.cuda.is_available():
    print("❌ CRITICAL ERROR: CUDA is not available!")
    print("This training script requires a CUDA-capable GPU.")
    print("Please ensure:")
    print("1. You have an NVIDIA GPU")
    print("2. CUDA drivers are installed")
    print("3. PyTorch with CUDA support is installed")
    print("4. Power plan is set to HIGH PERFORMANCE (not power saver)")
    sys.exit(1)

print("✅ CUDA is available - ULTRA FAST VIDEO-ONLY GPU training will be enabled")
print(f"🔧 CUDA Device: {torch.cuda.get_device_name(0)}")
print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# Force CUDA device and memory allocation
torch.cuda.set_device(0)
torch.cuda.empty_cache()

# Optimize CUDA settings for maximum speed
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tqdm import tqdm
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class VideoOnlyDataset(Dataset):
    """VIDEO-ONLY dataset for deepfake detection training"""
    
    def __init__(self, video_paths: List[str], labels: List[int], target_size: int = 224):
        self.video_paths = video_paths
        self.labels = labels
        self.target_size = target_size  # Fixed: properly define target_size
        self.frames_per_video = 5  # Extract 5 frames per video
        
        # Initialize face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Pre-load and cache all video frames for ultra-fast training
        logger.info("Pre-loading VIDEO FRAMES for ultra-fast training...")
        self.cached_frames = []
        self.cached_labels = []
        
        # Check if cached data exists
        cache_file = f'cached_video_frames_{self.frames_per_video}frames.pth'
        if os.path.exists(cache_file):
            logger.info(f"Loading cached video frames from {cache_file}")
            try:
                cached_data = torch.load(cache_file)
                self.cached_frames = cached_data['frames']
                self.cached_labels = cached_data['labels']
                logger.info(f"Loaded {len(self.cached_frames)} cached frames")
                return
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
        
        # Process videos and cache frames
        for i, (path, label) in enumerate(tqdm(zip(video_paths, labels), 
                                              total=len(video_paths), 
                                              desc="Caching video frames")):
            try:
                frames = self._extract_video_frames(path)
                if frames:
                    for frame in frames:
                        self.cached_frames.append(frame)
                        self.cached_labels.append(label)
            except Exception as e:
                logger.error(f"Error processing video {path}: {e}")
                continue
        
        # Save cache for future use
        if self.cached_frames:
            try:
                os.makedirs('cache', exist_ok=True)
                torch.save({
                    'frames': self.cached_frames,
                    'labels': self.cached_labels
                }, cache_file)
                logger.info(f"Saved {len(self.cached_frames)} frames to cache")
            except Exception as e:
                logger.warning(f"Failed to save cache: {e}")
        
        logger.info(f"Dataset initialized with {len(self.cached_frames)} frames from {len(video_paths)} videos")
        
    def __len__(self):
        return len(self.cached_frames)
    
    def _extract_video_frames(self, video_path: str) -> List[np.ndarray]:
        """Extract multiple frames from video for better training diversity"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.warning(f"Could not open video: {video_path}")
                return []
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / fps if fps > 0 else 0
            
            # Extract 5 frames: start, 25%, 50%, 75%, end
            frame_positions = [0, 0.25, 0.5, 0.75, 1.0]
            frames = []
            
            for pos in frame_positions:
                frame_idx = int(total_frames * pos)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Face detection and cropping
                    face_crop = self._ultra_fast_face_detect(frame_rgb)
                    
                    # Resize to target size
                    face_resized = cv2.resize(face_crop, (self.target_size, self.target_size))
                    
                    frames.append(face_resized)
                else:
                    # If frame extraction fails, try to get any available frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if ret:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        face_crop = self._ultra_fast_face_detect(frame_rgb)
                        face_resized = cv2.resize(face_crop, (self.target_size, self.target_size))
                        frames.append(face_resized)
            
            cap.release()
            
            if not frames:
                logger.warning(f"No frames extracted from video: {video_path}")
                return []
            
            logger.info(f"Extracted {len(frames)} frames from {video_path}")
            return frames
            
        except Exception as e:
            logger.error(f"Error extracting frames from {video_path}: {e}")
            return []
    
    def _ultra_fast_face_detect(self, frame: np.ndarray) -> np.ndarray:
        """Ultra-fast face detection using OpenCV Haar cascade"""
        try:
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            
            # Use OpenCV's Haar cascade for speed
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                # Get the largest face
                x, y, w, h = max(faces, key=lambda x: x[2] * x[3])
                
                # Add padding around face
                padding = 0.3
                x = max(0, int(x - w * padding))
                y = max(0, int(y - h * padding))
                w = min(frame.shape[1] - x, int(w * (1 + 2 * padding)))
                h = min(frame.shape[0] - y, int(h * (1 + 2 * padding)))
                
                # Crop face region
                face_crop = frame[y:y+h, x:x+w]
                
                if face_crop.size > 0:
                    return face_crop
            
            # If no face detected, return the original frame
            return frame
            
        except Exception as e:
            logger.warning(f"Face detection failed: {e}")
            return frame
    
    def __getitem__(self, idx):
        """Get cached frame and label"""
        if idx >= len(self.cached_frames):
            raise IndexError(f"Index {idx} out of range")
        
        frame = self.cached_frames[idx]
        label = self.cached_labels[idx]
        
        # Convert numpy array to tensor
        if isinstance(frame, np.ndarray):
            # Convert to tensor and normalize
            frame_tensor = torch.from_numpy(frame).float()
            frame_tensor = frame_tensor.permute(2, 0, 1)  # HWC to CHW
            frame_tensor = frame_tensor / 255.0  # Normalize to [0, 1]
            
            # Apply normalization
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            frame_tensor = (frame_tensor - mean) / std
            
            return frame_tensor, label
        else:
            # If frame is already a tensor, return as is
            return frame, label

class DeepfakeDetector(nn.Module):
    """Ultra-fast deep learning model for deepfake detection"""
    
    def __init__(self, num_classes=2, pretrained=True):
        super(DeepfakeDetector, self).__init__()
        
        # Use EfficientNet-B4 as backbone with proper initialization
        if pretrained:
            self.backbone = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
        else:
            self.backbone = models.efficientnet_b4(weights=None)
        
        # Modify the classifier for speed
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # Extract features from backbone
        features = self.backbone.features(x)
        
        # Global average pooling
        pooled = nn.functional.adaptive_avg_pool2d(features, 1)
        flattened = torch.flatten(pooled, 1)
        
        # Classification
        output = self.backbone.classifier(flattened)
        
        return output

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience: int = 15, min_delta: float = 0.001, verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_score: float) -> bool:
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                logger.info(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                if self.verbose:
                    logger.info("Early stopping triggered")
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        return self.early_stop

class UltraFastVideoTrainer:
    """Ultra-fast VIDEO-ONLY training class for deepfake detection"""
    
    def __init__(self, model: nn.Module, config: Dict[str, Any] = None):
        """Initialize the trainer with configuration"""
        if config is None:
            self.config = self._load_config()
        else:
            self.config = config
        
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Enhanced optimizer with better parameters
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Enhanced learning rate scheduler with warmup
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=self.config['scheduler_patience'],
            min_lr=self.config['min_lr'],
            verbose=True
        )
        
        # Enhanced loss function with label smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=self.config['label_smoothing'])
        
        # Early stopping with better patience
        self.early_stopping = EarlyStopping(
            patience=self.config['early_stopping_patience'],
            min_delta=0.001,
            verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rates': []
        }
        
        # Pre-allocate GPU memory
        self._preallocate_gpu_memory()
        
        logger.info("Ultra Fast Video Trainer initialized with advanced techniques!")
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Optimizer: AdamW with weight decay {self.config['weight_decay']}")
        logger.info(f"   Loss: CrossEntropy with label smoothing {self.config['label_smoothing']}")
        logger.info(f"   Scheduler: ReduceLROnPlateau with patience {self.config['scheduler_patience']}")
        logger.info(f"   Early Stopping: Patience {self.config['early_stopping_patience']}")
    
    def _preallocate_gpu_memory(self):
        """Pre-allocate GPU memory for maximum speed"""
        try:
            # Create multiple large tensors to force GPU memory allocation
            tensors = []
            for i in range(10):  # Reduced from 20 to 10 for memory safety
                # Vary tensor sizes for memory pressure
                size = 128 + (i * 32)  # Reduced sizes for memory safety
                tensor = torch.randn(1, 3, size, size, device=self.device)
                tensors.append(tensor)
                
                # Perform operations to ensure GPU is active
                _ = torch.sum(tensor)
                _ = torch.mean(tensor)
                _ = torch.std(tensor)
            
            # Create additional memory pressure (reduced size)
            large_batch = torch.randn(32, 3, 256, 256, device=self.device)  # Reduced from 64x512x512
            _ = torch.sum(large_batch)
            
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() / 1024**3
            print(f"🔧 GPU Memory allocated: {allocated:.2f} GB")
            
            # Keep tensors in memory
            self._gpu_tensors = tensors
            self._large_batch = large_batch
            
        except Exception as e:
            print(f"⚠️ GPU pre-allocation failed: {e}")
    
    def _load_config(self):
        """Load training configuration with enhanced parameters"""
        try:
            with open('training_config.json', 'r') as f:
                config = json.load(f)
                self.config = config
        except FileNotFoundError:
            # Enhanced default configuration for 100 epochs
            self.config = {
                'epochs': 100,
                'batch_size': 32,
                'learning_rate': 0.001,
                'weight_decay': 0.0001,
                'patience': 10,
                'target_size': 224,
                'frames_per_video': 5,
                'early_stopping_patience': 15,
                'scheduler_patience': 8,
                'min_lr': 0.00001,
                'warmup_epochs': 5,
                'mixup_alpha': 0.2,
                'label_smoothing': 0.1,
                'gradient_clip': 1.0,
                'accumulation_steps': 2
            }
        
        logger.info("Training Configuration:")
        logger.info(f"   Epochs: {self.config['epochs']}")
        logger.info(f"   Batch Size: {self.config['batch_size']}")
        logger.info(f"   Learning Rate: {self.config['learning_rate']}")
        logger.info(f"   Frames per Video: {self.config['frames_per_video']}")
        logger.info(f"   Early Stopping Patience: {self.config['early_stopping_patience']}")
        logger.info(f"   Mixup Alpha: {self.config['mixup_alpha']}")
        logger.info(f"   Label Smoothing: {self.config['label_smoothing']}")
        logger.info(f"   Gradient Clipping: {self.config['gradient_clip']}")
        logger.info(f"   Accumulation Steps: {self.config['accumulation_steps']}")
        
        return self.config
    
    def prepare_data(self) -> Tuple[DataLoader, DataLoader]:
        """Prepare VIDEO-ONLY training and validation data with maximum speed optimization"""
        print("📁 Preparing VIDEO-ONLY dataset for ultra-fast training...")
        
        # Define video paths - focus only on video files
        train_real_dir = Path("Dataset/Train/Real")
        train_fake_dir = Path("Dataset/Train/Fake")
        val_real_dir = Path("Dataset/Validation/Real")
        val_fake_dir = Path("Dataset/Validation/Fake")
        
        # Old video dataset paths
        old_original_dir = Path("DFD_original sequences")
        old_manipulated_dir = Path("DFD_manipulated_sequences/DFD_manipulated_sequences")
        
        # Collect ONLY video file paths
        train_real_videos = []
        train_fake_videos = []
        val_real_videos = []
        val_fake_videos = []
        
        # New video dataset
        if train_real_dir.exists():
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']:
                train_real_videos.extend(list(train_real_dir.glob(ext)))
        
        if train_fake_dir.exists():
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']:
                train_fake_videos.extend(list(train_fake_dir.glob(ext)))
        
        if val_real_dir.exists():
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']:
                val_real_videos.extend(list(val_real_dir.glob(ext)))
        
        if val_fake_dir.exists():
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']:
                val_fake_videos.extend(list(val_fake_dir.glob(ext)))
        
        # Old video dataset
        if old_original_dir.exists():
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']:
                train_real_videos.extend(list(old_original_dir.glob(ext)))
        
        if old_manipulated_dir.exists():
            for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']:
                train_fake_videos.extend(list(old_manipulated_dir.glob(ext)))
        
        print("VIDEO-ONLY Dataset Summary:")
        print(f"   Training Real Videos: {len(train_real_videos)} files")
        print(f"   Training Fake Videos: {len(train_fake_videos)} files")
        print(f"   Validation Real Videos: {len(val_real_videos)} files")
        print(f"   Validation Fake Videos: {len(val_fake_videos)} files")
        print(f"   Total Videos: {len(train_real_videos) + len(train_fake_videos) + len(val_real_videos) + len(val_fake_videos)}")
        print(f"   Frames per Video: {self.config.get('frames_per_video', 5)}")
        
        if len(train_real_videos) == 0 and len(train_fake_videos) == 0:
            print("❌ ERROR: No video files found!")
            print("Please ensure you have video files (.mp4, .avi, .mov, .mkv, .wmv, .flv) in your dataset folders.")
            sys.exit(1)
        
        # Create labels: 0 for real, 1 for fake
        train_videos = train_real_videos + train_fake_videos
        train_labels = [0] * len(train_real_videos) + [1] * len(train_fake_videos)
        
        val_videos = val_real_videos + val_fake_videos
        val_labels = [0] * len(val_real_videos) + [1] * len(val_fake_videos)
        
        # If no validation videos, create validation set from training data
        if len(val_videos) == 0:
            print("⚠️  No validation videos found! Creating validation set from training data...")
            
            # Split training data: 80% train, 20% validation
            total_train = len(train_videos)
            split_idx = int(total_train * 0.8)
            
            # Shuffle the data first
            import random
            combined = list(zip(train_videos, train_labels))
            random.shuffle(combined)
            train_videos, train_labels = zip(*combined)
            
            # Split
            val_videos = train_videos[split_idx:]
            val_labels = train_labels[split_idx:]
            train_videos = train_videos[:split_idx]
            train_labels = train_labels[:split_idx]
            
            print(f"   Split training data: {len(train_videos)} train, {len(val_videos)} validation")
        
        # Create VIDEO-ONLY datasets with caching for speed
        train_dataset = VideoOnlyDataset(
            [str(f) for f in train_videos],
            train_labels,
            target_size=self.config.get('target_size', 224)
        )
        
        val_dataset = VideoOnlyDataset(
            [str(f) for f in val_videos],
            val_labels,
            target_size=self.config.get('target_size', 224)
        )
        
        # Create data loaders with MEMORY-OPTIMIZED batch sizes
        # Calculate optimal batch size based on GPU memory and frames per video
        frames_per_video = self.config.get('frames_per_video', 3)
        base_batch_size = self.config['batch_size']
        
        # Reduce batch size for memory safety
        if frames_per_video >= 3:
            effective_batch_size = max(16, min(base_batch_size // 2, 32))  # Conservative batch size
        else:
            effective_batch_size = max(16, min(base_batch_size, 48))
        
        print(f"🔧 Using MEMORY-OPTIMIZED batch size: {effective_batch_size}")
        print(f"   Base batch size: {base_batch_size}")
        print(f"   Frames per video: {frames_per_video}")
        print(f"   Memory optimization: Reduced batch size for GPU safety")
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=effective_batch_size,
            shuffle=True,
            num_workers=0,  # Disable multiprocessing for Windows compatibility
            pin_memory=True,  # Force GPU memory pinning
            drop_last=True,  # Drop incomplete batches for consistent training
            persistent_workers=False  # Disable for Windows
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=0,  # Disable multiprocessing for Windows compatibility
            pin_memory=True,  # Force GPU memory pinning
            drop_last=True,  # Drop incomplete batches for consistent training
            persistent_workers=False  # Disable for Windows
        )
        
        return train_loader, val_loader
    
    def _mixup_data(self, data: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Apply mixup augmentation for better generalization"""
        if self.config['mixup_alpha'] > 0:
            lam = np.random.beta(self.config['mixup_alpha'], self.config['mixup_alpha'])
            batch_size = data.size(0)
            index = torch.randperm(batch_size).to(self.device)
            
            mixed_data = lam * data + (1 - lam) * data[index, :]
            labels_a, labels_b = labels, labels[index]
            return mixed_data, labels_a, labels_b, lam
        else:
            return data, labels, labels, 1.0
    
    def _mixup_criterion(self, pred: torch.Tensor, labels_a: torch.Tensor, labels_b: torch.Tensor, lam: float) -> torch.Tensor:
        """Mixup loss calculation"""
        return lam * self.criterion(pred, labels_a) + (1 - lam) * self.criterion(pred, labels_b)
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch with enhanced techniques"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Progress bar
        progress_bar = tqdm(train_loader, desc=f"Training Epoch", leave=False)
        
        for batch_idx, (data, labels) in enumerate(progress_bar):
            data, labels = data.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
            
            # Apply mixup augmentation
            mixed_data, labels_a, labels_b, lam = self._mixup_data(data, labels)
            
            # Forward pass
            outputs = self.model(mixed_data)
            
            # Calculate mixup loss
            loss = self._mixup_criterion(outputs, labels_a, labels_b, lam)
            
            # Backward pass with gradient accumulation
            loss = loss / self.config['accumulation_steps']
            loss.backward()
            
            # Gradient clipping for stability
            if (batch_idx + 1) % self.config['accumulation_steps'] == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['gradient_clip'])
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            # Calculate accuracy (use original labels for accuracy)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update loss
            total_loss += loss.item() * self.config['accumulation_steps']
            
            # Update progress bar
            if batch_idx % 20 == 0:
                progress_bar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100 * correct / total:.2f}%'
                })
            
            # Force GPU usage and clear cache
            if batch_idx % 100 == 0:
                self._force_gpu_usage()
            
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()
        
        # Clear cache at end of epoch
        torch.cuda.empty_cache()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Validate with maximum speed"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(tqdm(val_loader, desc="🔍 Fast Video Validation")):
                data, target = data.to(self.device, non_blocking=True), target.to(self.device, non_blocking=True)
                
                # Verify data is on GPU (check first batch only)
                if batch_idx == 0:
                    print(f"🔍 Validation data device: {data.device}")
                    print(f"🔍 Validation target device: {target.device}")
                    if not data.is_cuda or not target.is_cuda:
                        print("❌ ERROR: Validation data is not on GPU!")
                        sys.exit(1)
                    else:
                        print("✅ Validation data successfully moved to GPU")
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
                
                # Memory cleanup every few batches
                if batch_idx % 10 == 0:
                    torch.cuda.empty_cache()
        
        # Final memory cleanup
        torch.cuda.empty_cache()
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def _force_gpu_usage(self):
        """Force GPU memory usage to ensure maximum utilization"""
        try:
            # Refresh stored tensors to maintain GPU pressure
            if hasattr(self, '_gpu_tensors'):
                for tensor in self._gpu_tensors:
                    tensor.data = torch.randn_like(tensor)
                    _ = torch.sum(tensor)
                    _ = torch.mean(tensor)
            
            # Refresh large batch
            if hasattr(self, '_large_batch'):
                self._large_batch.data = torch.randn_like(self._large_batch)
                _ = torch.sum(self._large_batch)
            
            torch.cuda.synchronize()
            
        except Exception as e:
            print(f"⚠️ GPU forcing failed: {e}")
    
    def _monitor_gpu_usage(self):
        """Monitor and display GPU usage"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"💾 GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved, {total:.1f}GB total")
            print(f"🔧 GPU Memory Usage: {(allocated/total)*100:.1f}%")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, List[float]]:
        """Train the model with enhanced monitoring"""
        logger.info("Starting enhanced training with advanced techniques!")
        logger.info(f"   Total epochs: {self.config['epochs']}")
        logger.info(f"   Training samples: {len(train_loader.dataset)}")
        logger.info(f"   Validation samples: {len(val_loader.dataset)}")
        
        best_val_acc = 0.0
        start_time = time.time()
        
        for epoch in range(self.config['epochs']):
            epoch_start = time.time()
            
            # Learning rate warmup for first few epochs
            if epoch < self.config['warmup_epochs']:
                warmup_factor = (epoch + 1) / self.config['warmup_epochs']
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.config['learning_rate'] * warmup_factor
            
            logger.info(f"\n{'='*60}")
            logger.info(f"EPOCH {epoch+1}/{self.config['epochs']}")
            logger.info(f"   Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            logger.info(f"{'='*60}")
            
            # Training
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validation
            val_loss, val_acc = self.validate(val_loader)
            
            # Update learning rate scheduler
            self.scheduler.step(val_acc)
            
            # Record learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start
            
            # Log epoch results
            logger.info(f"EPOCH {epoch+1} RESULTS:")
            logger.info(f"   Training Loss: {train_loss:.4f}")
            logger.info(f"   Training Accuracy: {train_acc:.2f}%")
            logger.info(f"   Validation Loss: {val_loss:.4f}")
            logger.info(f"   Validation Accuracy: {val_acc:.2f}%")
            logger.info(f"   Learning Rate: {current_lr:.6f}")
            logger.info(f"   Epoch Time: {epoch_time:.2f}s")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self._save_checkpoint(epoch, val_acc, is_best=True)
                logger.info(f"NEW BEST MODEL! Validation Accuracy: {val_acc:.2f}%")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self._save_checkpoint(epoch, val_acc, is_best=False)
                logger.info(f"Checkpoint saved at epoch {epoch+1}")
            
            # Early stopping check
            if self.early_stopping(val_acc):
                logger.info("Early stopping triggered!")
                break
            
            # Force GPU usage between epochs
            self._force_gpu_usage()
            torch.cuda.empty_cache()
        
        # Training completed
        total_time = time.time() - start_time
        logger.info(f"\n{'='*60}")
        logger.info("TRAINING COMPLETED!")
        logger.info(f"   Total Training Time: {total_time/3600:.2f} hours")
        logger.info(f"   Best Validation Accuracy: {best_val_acc:.2f}%")
        logger.info(f"   Final Training Accuracy: {self.history['train_acc'][-1]:.2f}%")
        logger.info(f"   Final Validation Accuracy: {self.history['val_acc'][-1]:.2f}%")
        logger.info(f"{'='*60}")
        
        # Save final model
        self._save_final_model()
        
        # Plot training history
        self._plot_training_history()
        
        return self.history
    
    def _save_checkpoint(self, epoch: int, val_acc: float, is_best: bool):
        """Save training checkpoint"""
        checkpoint_path = os.path.join('checkpoints', f'checkpoint_epoch_{epoch+1}.pth')
        os.makedirs('checkpoints', exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'config': self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"💾 Checkpoint saved to {checkpoint_path}")
    
    def _save_final_model(self):
        """Save the final trained model"""
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        model_path = os.path.join('models', 'final_model.pth')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'history': self.history,
            'device': str(self.device)
        }, model_path)
        print(f"💾 Final model saved to {model_path}")
    
    def _plot_training_history(self):
        """Plot training history"""
        plt.figure(figsize=(15, 5))
        
        # Loss plot
        plt.subplot(1, 2, 1)
        plt.plot(self.history['train_loss'], label='Training Loss', color='blue')
        plt.plot(self.history['val_loss'], label='Validation Loss', color='red')
        plt.title('VIDEO-ONLY Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # Accuracy plot
        plt.subplot(1, 2, 2)
        plt.plot(self.history['train_acc'], label='Training Accuracy', color='blue')
        plt.plot(self.history['val_acc'], label='Validation Accuracy', color='red')
        plt.title('VIDEO-ONLY Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        
        # Save plot
        os.makedirs('plots', exist_ok=True)
        plt.savefig('plots/ultra_fast_video_training_history.png', dpi=300, bbox_inches='tight')
        print("📊 Training history plot saved to plots/ultra_fast_video_training_history.png")
        plt.show()

def main():
    """Main training function with enhanced configuration"""
    parser = argparse.ArgumentParser(description='Enhanced Deepfake Detector Training')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--frames-per-video', type=int, default=5, help='Number of frames to extract per video')
    
    args = parser.parse_args()
    
    # Force GPU usage - exit if no GPU available
    if not torch.cuda.is_available():
        logger.error("❌ ERROR: No GPU detected! This training requires GPU.")
        logger.error("Please ensure CUDA is properly installed and GPU is available.")
        logger.error("Also check that power plan is set to HIGH PERFORMANCE, not power saver!")
        sys.exit(1)
    
    # Force CUDA device and aggressive GPU memory management
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    
    logger.info(f"ENHANCED GPU training on: {device}")
    
    # Optimize GPU settings for maximum speed
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Force GPU memory allocation for speed
    logger.info("Pre-allocating GPU memory for maximum speed...")
    
    try:
        # Create model
        model = DeepfakeDetector()
        model.to(device)
        
        # Force model to GPU and verify
        model = model.cuda()
        logger.info(f"Model device after cuda(): {next(model.parameters()).device}")
        
        # Verify CUDA is being used
        if not next(model.parameters()).is_cuda:
            logger.error("ERROR: Model is not on GPU!")
            sys.exit(1)
        else:
            logger.info("Model successfully moved to GPU")
        
        # Create trainer with enhanced configuration
        trainer = UltraFastVideoTrainer(model)
        
        # Prepare data
        train_loader, val_loader = trainer.prepare_data()
        
        # Start training
        history = trainer.train(train_loader, val_loader)
        
        logger.info("Enhanced training completed successfully!")
        logger.info(f"   Final Training Accuracy: {history['train_acc'][-1]:.2f}%")
        logger.info(f"   Final Validation Accuracy: {history['val_acc'][-1]:.2f}%")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
