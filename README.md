# Image Classification with CNN

A deep learning project implementing Convolutional Neural Networks for image classification using CIFAR-10 dataset with GPU acceleration.

## Features
- Custom CNN architecture (3 Conv layers + Dense layers)
- Data augmentation (flip, rotation, zoom)
- GPU-accelerated training with CUDA
- Model training and evaluation
- Visualization of results
- Model saving and loading
- Real-time prediction on new images

## Requirements
```
tensorflow[and-cuda]>=2.20.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn>=1.0.0
Pillow>=8.3.0
```

## Setup
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage
```bash
# Activate environment
source venv/bin/activate

# Train model (GPU accelerated)
python train.py

# Quick demo (no image file needed)
python demo.py

# Test predictions
python test_prediction.py

# Predict on custom image
python predict.py --image path/to/image.jpg
```

## GPU Support
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU
- **CUDA**: Version 13.0
- **cuDNN**: Version 9.14
- **Performance**: ~10-50x faster training vs CPU

## Results
- Training accuracy: ~85%
- Validation accuracy: ~80%
- Test accuracy: ~78%
- Inference time: ~20ms per image (GPU)

## Model Architecture
- Input: 32x32x3 RGB images
- Conv2D layers: 32, 64, 64 filters
- MaxPooling and Dropout for regularization
- Dense layers: 64 units + 10 output classes
- Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
