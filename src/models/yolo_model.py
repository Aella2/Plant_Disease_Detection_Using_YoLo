#!/usr/bin/env python3
"""
YOLO model implementation for plant disease detection
Supports YOLOv8 for object detection and instance segmentation
"""
import torch
from ultralytics import YOLO
from pathlib import Path
import yaml
from typing import Dict, List, Optional
import cv2
import numpy as np

class PlantDiseaseYOLO:
    def __init__(
        self,
        model_name: str = 'yolov8m.pt',
        device: str = 'auto',
        img_size: int = 640
    ):
        """
        Initialize YOLO model for plant disease detection
        
        Args:
            model_name: YOLO model variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
            device: Device to use ('cuda', 'cpu', or 'auto')
            img_size: Input image size
        """
        self.model_name = model_name
        self.img_size = img_size
        
        # Determine device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"🔧 Initializing YOLO model: {model_name}")
        print(f"💻 Using device: {self.device}")
        
        # Load model
        self.model = YOLO(model_name)
        
        # Model information
        print(f"✅ Model loaded successfully")
        print(f"📊 Parameters: {sum(p.numel() for p in self.model.model.parameters()):,}")
    
    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        project: str = 'models/checkpoints',
        name: str = 'plant_disease_yolo',
        patience: int = 50,
        save_period: int = 10,
        **kwargs
    ):
        """
        Train YOLO model on plant disease dataset
        
        Args:
            data_yaml: Path to dataset YAML configuration
            epochs: Number of training epochs
            batch_size: Training batch size
            img_size: Image size for training
            project: Project directory for saving runs
            name: Name of the training run
            patience: Early stopping patience
            save_period: Save checkpoint every N epochs
            **kwargs: Additional training arguments
        """
        print("\n" + "=" * 60)
        print("Starting YOLO Training")
        print("=" * 60)
        
        # Default training arguments
        train_args = {
            'data': data_yaml,
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': img_size,
            'project': project,
            'name': name,
            'patience': patience,
            'save_period': save_period,
            'device': self.device,
            
            # Optimization
            'optimizer': 'AdamW',
            'lr0': 0.001,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            
            # Augmentation (optimized for plant disease detection)
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'degrees': 10.0,
            'translate': 0.1,
            'scale': 0.5,
            'shear': 0.0,
            'perspective': 0.0,
            'flipud': 0.5,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.1,
            
            # Other settings
            'verbose': True,
            'plots': True,
            'save': True,
            'save_json': True,
            'cache': False,  # Set to True if you have enough RAM
        }
        
        # Update with custom arguments
        train_args.update(kwargs)
        
        print(f"\n📋 Training Configuration:")
        for key, value in train_args.items():
            print(f"  {key}: {value}")
        
        # Start training
        try:
            results = self.model.train(**train_args)
            
            print("\n" + "=" * 60)
            print("✅ Training Complete!")
            print("=" * 60)
            print(f"Best weights: {self.model.trainer.best}")
            print(f"Last weights: {self.model.trainer.last}")
            
            return results
            
        except Exception as e:
            print(f"\n❌ Training failed: {e}")
            raise
    
    def validate(
        self,
        data_yaml: str,
        split: str = 'val',
        save_json: bool = True,
        **kwargs
    ):
        """
        Validate model on validation or test set
        
        Args:
            data_yaml: Path to dataset YAML configuration
            split: 'val' or 'test'
            save_json: Save results in JSON format
            **kwargs: Additional validation arguments
        """
        print(f"\n🔍 Validating on {split} set...")
        
        val_args = {
            'data': data_yaml,
            'split': split,
            'device': self.device,
            'save_json': save_json,
            'plots': True,
        }
        val_args.update(kwargs)
        
        results = self.model.val(**val_args)
        
        print("\n📊 Validation Results:")
        print(f"  mAP50: {results.box.map50:.4f}")
        print(f"  mAP50-95: {results.box.map:.4f}")
        print(f"  Precision: {results.box.mp:.4f}")
        print(f"  Recall: {results.box.mr:.4f}")
        
        return results
    
    def predict(
        self,
        source: str,
        conf: float = 0.25,
        iou: float = 0.45,
        save: bool = True,
        save_txt: bool = True,
        save_conf: bool = True,
        project: str = 'outputs/predictions',
        name: str = 'exp',
        **kwargs
    ):
        """
        Make predictions on images or video
        
        Args:
            source: Path to image, directory, video, or camera (0)
            conf: Confidence threshold
            iou: IoU threshold for NMS
            save: Save predictions
            save_txt: Save results in txt format
            save_conf: Save confidence scores
            project: Project directory
            name: Experiment name
            **kwargs: Additional prediction arguments
        """
        predict_args = {
            'source': source,
            'conf': conf,
            'iou': iou,
            'save': save,
            'save_txt': save_txt,
            'save_conf': save_conf,
            'project': project,
            'name': name,
            'device': self.device,
            'imgsz': self.img_size,
            'show_labels': True,
            'show_conf': True,
            'line_width': 2,
        }
        predict_args.update(kwargs)
        
        results = self.model.predict(**predict_args)
        
        return results
    
    def load_weights(self, weights_path: str):
        """Load trained weights"""
        print(f"📦 Loading weights from {weights_path}")
        self.model = YOLO(weights_path)
        print("✅ Weights loaded successfully")
    
    def export(
        self,
        format: str = 'onnx',
        simplify: bool = True,
        **kwargs
    ):
        """
        Export model to different formats
        
        Args:
            format: Export format (onnx, torchscript, coreml, tflite, etc.)
            simplify: Simplify ONNX model
            **kwargs: Additional export arguments
        """
        print(f"\n📤 Exporting model to {format.upper()} format...")
        
        export_args = {
            'format': format,
            'simplify': simplify,
        }
        export_args.update(kwargs)
        
        path = self.model.export(**export_args)
        
        print(f"✅ Model exported to: {path}")
        return path

def create_training_config():
    """Create a sample training configuration"""
    config = {
        'model': {
            'name': 'yolov8m.pt',  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
            'img_size': 640,
        },
        'training': {
            'epochs': 100,
            'batch_size': 16,
            'patience': 50,
            'save_period': 10,
        },
        'hyperparameters': {
            'lr0': 0.001,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
        },
        'augmentation': {
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'degrees': 10.0,
            'translate': 0.1,
            'scale': 0.5,
            'mosaic': 1.0,
            'mixup': 0.1,
        }
    }
    
    return config

def main():
    """Example usage"""
    print("=" * 60)
    print("Plant Disease Detection - YOLO Model")
    print("=" * 60)
    
    # Initialize model
    model = PlantDiseaseYOLO(
        model_name='yolov8m.pt',
        device='auto',
        img_size=640
    )
    
    # Check if data is ready
    data_yaml = Path('configs/plant_disease.yaml')
    if not data_yaml.exists():
        print("\n⚠️  Dataset configuration not found!")
        print("Please run the data preprocessing script first")
        return
    
    # Example: Start training
    print("\n💡 To start training, use:")
    print(f"  model.train(data_yaml='{data_yaml}', epochs=100, batch_size=16)")
    
    # Save configuration
    config = create_training_config()
    config_path = Path('configs/yolo_training_config.yaml')
    config_path.parent.mkdir(exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"\n✅ Training configuration saved to {config_path}")

if __name__ == "__main__":
    main()
