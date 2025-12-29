# 🚀 Quick Start Guide - Plant Disease Detection

Get started in 5 minutes!

## ⚡ Super Quick Setup

### 1. Install Dependencies (2 minutes)
```bash
pip install torch torchvision ultralytics opencv-python pillow numpy matplotlib albumentations kaggle
```

### 2. Setup Project (1 minute)
```bash
python setup_project.py
```

### 3. Download Sample Data (2 minutes)
```bash
# Option A: Quick samples (no API needed)
python src/data/download_data.py
# Choose option 3

# Option B: Full dataset (requires Kaggle API)
# Configure Kaggle: https://www.kaggle.com/docs/api
python src/data/download_data.py
# Choose option 1
```

## 🎯 Quick Training

### Fastest Way (5-10 minutes on GPU)
```bash
# Small model, few epochs for testing
python train.py \
    --model yolo \
    --yolo-model yolov8n.pt \
    --epochs 5 \
    --batch-size 16 \
    --img-size 416
```

### Production Training (Several hours)
```bash
# Medium model, full training
python train.py \
    --model yolo \
    --yolo-model yolov8m.pt \
    --epochs 100 \
    --batch-size 16
```

## 🔍 Quick Inference

```bash
# Predict on single image
python inference.py \
    --model models/checkpoints/plant_disease/weights/best.pt \
    --source path/to/image.jpg \
    --conf-threshold 0.25 \
    --show

# Predict on folder
python inference.py \
    --model models/checkpoints/plant_disease/weights/best.pt \
    --source path/to/images/ \
    --save-txt
```

## 📊 Quick Evaluation

```bash
python evaluate.py \
    --model models/checkpoints/plant_disease/weights/best.pt \
    --data configs/plant_disease.yaml \
    --split test
```

## 🎓 Learning Path for Beginners

### Day 1: Understanding (2-3 hours)
1. Read README.md
2. Run `notebooks/01_complete_tutorial.ipynb`
3. Explore sample images

### Day 2: Data Preparation (2-3 hours)
1. Download full dataset
2. Run preprocessing
3. Understand YOLO format
4. Visualize augmentations

### Day 3: First Training (4-6 hours)
1. Train small model (yolov8n, 10 epochs)
2. Monitor training metrics
3. Evaluate results
4. Make predictions

### Day 4-7: Experimentation (10-20 hours)
1. Try different models
2. Tune hyperparameters
3. Add custom data
4. Build web interface

## 🔧 Troubleshooting

### Issue: Out of Memory
**Solution:**
```bash
# Reduce batch size
python train.py --batch-size 8

# Use smaller model
python train.py --yolo-model yolov8n.pt

# Reduce image size
python train.py --img-size 416
```

### Issue: Slow Training
**Solution:**
```bash
# Check GPU availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Use smaller model for testing
python train.py --yolo-model yolov8n.pt --epochs 10

# Enable mixed precision (automatic in YOLOv8)
```

### Issue: Low Accuracy
**Solutions:**
- Train longer (increase epochs)
- Use larger model
- Check data quality
- Adjust augmentation
- Balance dataset classes

## 📱 Quick Commands Cheat Sheet

```bash
# Setup
python setup_project.py

# Download data
python src/data/download_data.py

# Preprocess
python src/data/preprocessing.py

# Train YOLO (fastest)
python train.py --model yolo --epochs 10

# Train DETR (advanced)
python train.py --model detr --epochs 20

# Evaluate
python evaluate.py --model path/to/weights.pt --data configs/plant_disease.yaml

# Predict image
python inference.py --model path/to/weights.pt --source image.jpg --show

# Predict video
python inference.py --model path/to/weights.pt --source video.mp4

# Webcam
python inference.py --model path/to/weights.pt --source 0 --show

# Export model
from src.models.yolo_model import PlantDiseaseYOLO
model = PlantDiseaseYOLO()
model.load_weights('path/to/weights.pt')
model.export(format='onnx')
```

## 🎯 Expected Results

### After Quick Training (5 epochs)
- mAP50: 0.30-0.50
- Good for testing pipeline
- Not production-ready

### After Full Training (100 epochs)
- mAP50: 0.70-0.90
- Production-ready
- Good generalization

## 🔥 Pro Tips

1. **Start Small**: Begin with yolov8n and 5 epochs
2. **Check GPU**: Ensure CUDA is working
3. **Monitor Training**: Watch loss curves
4. **Validate Often**: Check on validation set
5. **Save Checkpoints**: Don't lose progress
6. **Visualize Results**: Understand what works
7. **Iterate Fast**: Quick experiments > long training
8. **Use Notebooks**: Jupyter for exploration

## 📚 Next Steps

### Beginner
- Complete tutorial notebook
- Train on sample data
- Make first predictions

### Intermediate
- Train on full dataset
- Tune hyperparameters
- Add custom classes
- Build simple web interface

### Advanced
- Implement DETR
- Add temporal tracking
- Deploy to production
- Contribute improvements

## 🆘 Need Help?

1. Check README.md for detailed docs
2. Run tutorial notebook
3. Check GitHub issues
4. Ask on Stack Overflow
5. Email: support@example.com

## 🌟 Success Stories

**What you can build:**
- Mobile app for farmers
- Web service for plant clinics
- Edge device for greenhouses
- Research tool for agriculture
- Educational platform

**Time to production:**
- Quick prototype: 1 day
- Working system: 1 week
- Production-ready: 2-4 weeks

---

**Ready? Let's start! 🚀**

```bash
# Run this to begin:
python setup_project.py
python src/data/download_data.py
python train.py --model yolo --epochs 5
```

**Good luck! 🌿🔬**
