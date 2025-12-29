# 🌱 Plant Disease Detection System

A comprehensive deep learning system for detecting and localizing plant diseases and pests in crop field images using state-of-the-art object detection models (YOLO and DETR).

## 🎯 Project Goals

- **Detect** diseased leaves, pests, and nutrient deficiencies in plant images
- **Localize** affected regions with accurate bounding boxes
- **Classify** disease types with high confidence
- **Handle** various lighting conditions and environmental factors
- **Support** both real-time and batch processing

## 📊 Features

- **Multi-Model Support**: YOLO (YOLOv8) and DETR architectures
- **Comprehensive Data Pipeline**: Download, preprocessing, and augmentation
- **Advanced Augmentation**: Simulates various lighting, weather, and environmental conditions
- **High-Resolution Support**: Image tiling for large images
- **Detailed Evaluation**: AP50, IoU, precision, recall metrics
- **Real-time Inference**: Support for images, videos, and webcam
- **Disease Information**: Integrated disease database with treatment recommendations

## 🏗️ Project Structure

```
plant-disease-detection/
├── configs/                      # Configuration files
│   ├── plant_disease.yaml       # Dataset configuration
│   └── yolo_training_config.yaml
├── data/
│   ├── raw/                     # Raw downloaded data
│   │   ├── plantvillage/
│   │   └── kaggle/
│   └── processed/               # Processed data in YOLO format
│       ├── train/
│       ├── val/
│       └── test/
├── models/
│   ├── checkpoints/             # Training checkpoints
│   └── best/                    # Best model weights
├── outputs/
│   ├── predictions/             # Inference results
│   ├── visualizations/          # Result visualizations
│   └── metrics/                 # Evaluation metrics
├── src/
│   ├── data/
│   │   ├── download_data.py    # Data download utilities
│   │   └── preprocessing.py    # Data preprocessing
│   ├── models/
│   │   ├── yolo_model.py       # YOLO implementation
│   │   └── detr_model.py       # DETR implementation
│   ├── training/
│   ├── evaluation/
│   └── utils/
├── notebooks/                   # Jupyter notebooks for exploration
├── train.py                     # Training script
├── evaluate.py                  # Evaluation script
├── inference.py                 # Inference script
├── setup_project.py            # Project setup
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or create project directory
mkdir plant-disease-detection
cd plant-disease-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Setup Project Structure

```bash
python setup_project.py
```

### 3. Download Dataset

#### Option A: Using Kaggle API (Recommended)

```bash
# Configure Kaggle API
# 1. Go to https://www.kaggle.com/account
# 2. Create API token (kaggle.json)
# 3. Place it in ~/.kaggle/kaggle.json
# 4. Set permissions: chmod 600 ~/.kaggle/kaggle.json

# Download data
python src/data/download_data.py
```

#### Option B: Manual Download

1. Visit [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
2. Download and extract to `data/raw/plantvillage/`

### 4. Preprocess Data

```bash
python src/data/preprocessing.py
```

This will:
- Convert images to YOLO format
- Create train/val/test splits
- Generate configuration files
- Apply initial preprocessing

### 5. Train Model

#### Train YOLO (Recommended for beginners)

```bash
# Train with default settings
python train.py \
    --model yolo \
    --yolo-model yolov8m.pt \
    --epochs 100 \
    --batch-size 16 \
    --img-size 640

# Train with custom settings
python train.py \
    --model yolo \
    --yolo-model yolov8l.pt \
    --epochs 150 \
    --batch-size 8 \
    --device cuda
```

#### Train DETR (Advanced)

```bash
python train.py \
    --model detr \
    --detr-model facebook/detr-resnet-50 \
    --epochs 50 \
    --batch-size 4 \
    --learning-rate 1e-5
```

### 6. Evaluate Model

```bash
python evaluate.py \
    --model models/checkpoints/plant_disease/weights/best.pt \
    --data configs/plant_disease.yaml \
    --split test \
    --conf-threshold 0.25 \
    --iou-threshold 0.5 \
    --output-dir outputs/evaluation \
    --visualize
```

### 7. Run Inference

#### Single Image

```bash
python inference.py \
    --model models/checkpoints/plant_disease/weights/best.pt \
    --source path/to/image.jpg \
    --conf-threshold 0.25 \
    --save-txt \
    --show
```

#### Directory of Images

```bash
python inference.py \
    --model models/checkpoints/plant_disease/weights/best.pt \
    --source path/to/images/ \
    --conf-threshold 0.25 \
    --output-dir outputs/predictions
```

#### Video

```bash
python inference.py \
    --model models/checkpoints/plant_disease/weights/best.pt \
    --source path/to/video.mp4 \
    --conf-threshold 0.25
```

#### Webcam (Real-time)

```bash
python inference.py \
    --model models/checkpoints/plant_disease/weights/best.pt \
    --source 0 \
    --conf-threshold 0.25 \
    --show
```

## 📈 Model Selection Guide

### YOLO (Recommended for Most Use Cases)

**Pros:**
- ✅ Fast training and inference
- ✅ Excellent for real-time applications
- ✅ Good balance of accuracy and speed
- ✅ Easy to use and deploy
- ✅ Multiple model sizes (nano to extra-large)

**Cons:**
- ❌ May miss very small objects
- ❌ Less accurate than DETR on complex scenes

**Best For:**
- Real-time detection
- Edge devices
- Quick prototyping
- Production deployment

**Model Variants:**
- `yolov8n.pt`: Fastest, smallest (3M params)
- `yolov8s.pt`: Small (11M params)
- `yolov8m.pt`: **Recommended** - Medium (26M params)
- `yolov8l.pt`: Large (44M params)
- `yolov8x.pt`: Extra-large (68M params)

### DETR (Advanced Use Cases)

**Pros:**
- ✅ Better accuracy on complex scenes
- ✅ Excellent for small object detection
- ✅ No need for anchor boxes
- ✅ End-to-end trainable

**Cons:**
- ❌ Slower training
- ❌ Requires more computational resources
- ❌ Longer convergence time

**Best For:**
- Research and development
- High-accuracy requirements
- Complex multi-scale detection
- When computational resources are available

## 🎨 Data Augmentation

The system includes comprehensive augmentation strategies optimized for plant disease detection:

### Geometric Transformations
- Random rotation (90°)
- Horizontal and vertical flips
- Transpose

### Color Augmentations
- Brightness and contrast adjustments
- HSV transformations
- Gamma correction

### Environmental Simulations
- Gaussian noise (sensor noise)
- Motion blur (wind effects)
- Random shadows (time of day)
- Random fog (weather conditions)

### Advanced Techniques
- Mosaic augmentation
- MixUp
- CutOut

## 📊 Evaluation Metrics

### Primary Metrics

1. **AP50 (Average Precision @ IoU=0.50)**
   - Main metric for object detection
   - Measures precision-recall trade-off

2. **mAP50-95 (Mean Average Precision)**
   - Average over IoU thresholds 0.50 to 0.95
   - More strict metric

3. **IoU (Intersection over Union)**
   - Measures bounding box accuracy
   - Higher is better (0-1)

4. **Precision & Recall**
   - Precision: How many detections are correct
   - Recall: How many ground truths are detected

### Interpreting Results

| Metric | Excellent | Good | Fair | Poor |
|--------|-----------|------|------|------|
| AP50 | >0.90 | 0.70-0.90 | 0.50-0.70 | <0.50 |
| mAP50-95 | >0.70 | 0.50-0.70 | 0.30-0.50 | <0.30 |
| IoU | >0.75 | 0.60-0.75 | 0.50-0.60 | <0.50 |

## 🔧 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

```bash
# Reduce batch size
python train.py --batch-size 8

# Use smaller model
python train.py --yolo-model yolov8s.pt

# Reduce image size
python train.py --img-size 416
```

#### 2. Poor Detection Performance

- **Increase training epochs**: `--epochs 150`
- **Use larger model**: `--yolo-model yolov8l.pt`
- **Adjust augmentation**: Modify `src/data/preprocessing.py`
- **Check data quality**: Ensure annotations are correct

#### 3. Slow Training

- **Use smaller model**: `yolov8n.pt` or `yolov8s.pt`
- **Increase batch size**: If GPU memory allows
- **Enable mixed precision**: Automatically enabled in YOLOv8
- **Use data caching**: Set `cache=True` in training

#### 4. Kaggle API Errors

```bash
# Check API configuration
cat ~/.kaggle/kaggle.json

# Set correct permissions
chmod 600 ~/.kaggle/kaggle.json

# Verify API token on Kaggle website
```

## 🎯 Advanced Topics

### 1. Multi-Task Learning

Extend the system for simultaneous disease classification and localization:

```python
# In src/models/yolo_model.py
# Add classification head alongside detection
```

### 2. Temporal Consistency

For video or time-lapse analysis:

```python
# Track disease progression over time
# Implement object tracking (SORT, DeepSORT)
```

### 3. Large Image Tiling

For very high-resolution images:

```python
from src.data.preprocessing import DataPreprocessor

preprocessor = DataPreprocessor(...)
tiles = preprocessor.tile_large_image(
    image,
    tile_size=640,
    overlap=100
)
```

### 4. Drone Imagery

Special considerations for aerial imagery:
- Increase tile overlap (200-300 pixels)
- Use larger models for better small object detection
- Apply altitude-specific augmentations

## 📚 Dataset Information

### PlantVillage Dataset

- **Size**: ~54,000 images
- **Classes**: 38 disease categories
- **Plants**: Tomato, Potato, Pepper, etc.
- **Format**: Image-level labels (requires conversion)

### Custom Dataset

To use your own dataset:

1. Organize images in class folders:
   ```
   data/raw/custom/
   ├── class1/
   │   ├── img1.jpg
   │   └── img2.jpg
   └── class2/
       └── img3.jpg
   ```

2. Update preprocessing script:
   ```python
   preprocessor = DataPreprocessor(
       input_dir="data/raw/custom",
       output_dir="data/processed"
   )
   ```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Add more disease classes
- [ ] Implement attention mechanisms
- [ ] Add mobile deployment (TensorFlow Lite, ONNX)
- [ ] Create web interface
- [ ] Add disease progression tracking
- [ ] Implement active learning

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@software{plant_disease_detection,
  title = {Plant Disease Detection System},
  year = {2024},
  author = {Your Name},
  url = {https://github.com/yourusername/plant-disease-detection}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PlantVillage Dataset
- Ultralytics YOLOv8
- Hugging Face Transformers
- PyTorch Community

## 📞 Support

For questions or issues:
- Open an issue on GitHub
- Email: your.email@example.com
- Documentation: [Link to docs]

---

**Happy Detecting! 🌿🔬**
