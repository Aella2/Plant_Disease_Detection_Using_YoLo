#!/usr/bin/env python3
"""
Main training script for plant disease detection
Supports both YOLO and DETR models
"""
import argparse
import sys
from pathlib import Path
import yaml
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.yolo_model import PlantDiseaseYOLO
from src.models.detr_model import PlantDiseaseDETR

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train plant disease detection model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model selection
    parser.add_argument(
        '--model',
        type=str,
        default='yolo',
        choices=['yolo', 'detr'],
        help='Model architecture to use'
    )
    
    # Data arguments
    parser.add_argument(
        '--data',
        type=str,
        default='configs/plant_disease.yaml',
        help='Path to dataset YAML configuration'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Training batch size'
    )
    
    parser.add_argument(
        '--img-size',
        type=int,
        default=640,
        help='Input image size'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to use (cuda, cpu, or auto)'
    )
    
    # YOLO specific
    parser.add_argument(
        '--yolo-model',
        type=str,
        default='yolov8m.pt',
        choices=['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'],
        help='YOLO model variant'
    )
    
    # DETR specific
    parser.add_argument(
        '--detr-model',
        type=str,
        default='facebook/detr-resnet-50',
        help='DETR pretrained model name'
    )
    
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=1e-5,
        help='Learning rate (for DETR)'
    )
    
    # Output
    parser.add_argument(
        '--project',
        type=str,
        default='models/checkpoints',
        help='Project directory for saving results'
    )
    
    parser.add_argument(
        '--name',
        type=str,
        default='plant_disease',
        help='Experiment name'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    return parser.parse_args()

def train_yolo(args):
    """Train YOLO model"""
    print("\n" + "=" * 70)
    print("🌱 Training YOLO Model for Plant Disease Detection")
    print("=" * 70)
    
    # Initialize model
    model = PlantDiseaseYOLO(
        model_name=args.yolo_model,
        device=args.device,
        img_size=args.img_size
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        model.load_weights(args.resume)
        print(f"✅ Resumed from checkpoint: {args.resume}")
    
    # Start training
    results = model.train(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        project=args.project,
        name=args.name,
        patience=50,
        save_period=10,
    )
    
    # Validate on test set
    print("\n" + "=" * 70)
    print("📊 Evaluating on Test Set")
    print("=" * 70)
    
    test_results = model.validate(
        data_yaml=args.data,
        split='test'
    )
    
    print("\n✅ Training pipeline completed successfully!")
    
    return results, test_results

def train_detr(args):
    """Train DETR model"""
    print("\n" + "=" * 70)
    print("🌱 Training DETR Model for Plant Disease Detection")
    print("=" * 70)
    
    # Load dataset config
    with open(args.data, 'r') as f:
        data_config = yaml.safe_load(f)
    
    num_classes = data_config['nc']
    class_names = data_config['names']
    data_path = Path(data_config['path'])
    
    # Initialize model
    model = PlantDiseaseDETR(
        num_classes=num_classes,
        model_name=args.detr_model,
        device=args.device,
        img_size=args.img_size
    )
    
    # Create dataloaders
    train_loader, val_loader = model.create_dataloaders(
        train_image_dir=str(data_path / 'train/images'),
        train_ann_dir=str(data_path / 'train/labels'),
        val_image_dir=str(data_path / 'val/images'),
        val_ann_dir=str(data_path / 'val/labels'),
        class_names=class_names,
        batch_size=args.batch_size,
        num_workers=4
    )
    
    # Start training
    model.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        output_dir=f"{args.project}/{args.name}",
        save_steps=500,
        eval_steps=500
    )
    
    print("\n✅ Training pipeline completed successfully!")

def main():
    """Main training function"""
    args = parse_args()
    
    # Verify data configuration exists
    if not Path(args.data).exists():
        print(f"❌ Data configuration not found: {args.data}")
        print("Please run data preprocessing first:")
        print("  python src/data/preprocessing.py")
        sys.exit(1)
    
    # Display configuration
    print("\n" + "=" * 70)
    print("🔧 Training Configuration")
    print("=" * 70)
    print(f"Model: {args.model.upper()}")
    print(f"Data: {args.data}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Image Size: {args.img_size}")
    print(f"Device: {args.device}")
    
    if args.model == 'yolo':
        print(f"YOLO Variant: {args.yolo_model}")
    else:
        print(f"DETR Model: {args.detr_model}")
        print(f"Learning Rate: {args.learning_rate}")
    
    print("=" * 70)
    
    # Train model
    if args.model == 'yolo':
        train_yolo(args)
    else:
        train_detr(args)

if __name__ == "__main__":
    main()
