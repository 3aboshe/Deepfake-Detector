# Trained Models

This folder should contain the trained deepfake detection models.

## Download Trained Models

Due to file size limitations, the trained models are hosted externally.

### Download Link
**LimeWire Download:** [https://limewire.com/d/uj58x#FCxcbYWbN5](https://limewire.com/d/uj58x#FCxcbYWbN5)

### Model Files to Download
After downloading, place these files in this `models/` folder:

- `best_model.pth` - Best performing model from training
- `final_model.pth` - Final trained model

### File Structure
```
models/
├── README.md
├── best_model.pth    # Download from link above
└── final_model.pth   # Download from link above
```

### Alternative Download Methods
If the LimeWire link doesn't work, you can:
1. Train your own model using `train_deepfake_detector.py`
2. Use the untrained model (less accurate but functional)
3. Contact the repository owner for alternative download links

### Note
The system will work without these models but with reduced accuracy. For best results, download and place the trained models in this folder.
