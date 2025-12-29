#!/usr/bin/env python3
"""
DETR (Detection Transformer) implementation for plant disease detection
Using Hugging Face's transformers library
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DetrImageProcessor,
    DetrForObjectDetection,
    DetrConfig
)
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from tqdm import tqdm

class PlantDiseaseDataset(Dataset):
    """Custom dataset for DETR training"""
    
    def __init__(
        self,
        image_dir: str,
        annotation_dir: str,
        processor: DetrImageProcessor,
        class_names: List[str],
        augment: bool = False
    ):
        """
        Initialize dataset
        
        Args:
            image_dir: Directory containing images
            annotation_dir: Directory containing YOLO format annotations
            processor: DETR image processor
            class_names: List of class names
            augment: Whether to apply augmentation
        """
        self.image_dir = Path(image_dir)
        self.annotation_dir = Path(annotation_dir)
        self.processor = processor
        self.class_names = class_names
        self.augment = augment
        
        # Get all image files
        self.image_files = sorted(list(self.image_dir.glob('*.jpg')) + 
                                  list(self.image_dir.glob('*.png')))
        
        print(f"Loaded {len(self.image_files)} images from {image_dir}")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Load annotations (YOLO format)
        ann_path = self.annotation_dir / (img_path.stem + '.txt')
        
        boxes = []
        class_labels = []
        
        if ann_path.exists():
            with open(ann_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center, y_center, width, height = map(float, parts[1:5])
                        
                        # Convert YOLO format to DETR format (x_min, y_min, x_max, y_max)
                        # YOLO uses normalized coordinates
                        img_width, img_height = image.size
                        
                        x_min = (x_center - width / 2) * img_width
                        y_min = (y_center - height / 2) * img_height
                        x_max = (x_center + width / 2) * img_width
                        y_max = (y_center + height / 2) * img_height
                        
                        boxes.append([x_min, y_min, x_max, y_max])
                        class_labels.append(class_id)
        
        # Convert to required format
        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            'class_labels': torch.as_tensor(class_labels, dtype=torch.int64) if class_labels else torch.zeros((0,), dtype=torch.int64),
            'image_id': torch.tensor([idx]),
            'area': torch.as_tensor([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes], dtype=torch.float32) if boxes else torch.zeros((0,)),
            'iscrowd': torch.zeros((len(boxes),), dtype=torch.int64) if boxes else torch.zeros((0,), dtype=torch.int64)
        }
        
        # Process image
        encoding = self.processor(images=image, annotations=[target], return_tensors="pt")
        
        # Remove batch dimension
        pixel_values = encoding["pixel_values"].squeeze()
        target = {k: v.squeeze() if isinstance(v, torch.Tensor) else v for k, v in encoding["labels"][0].items()}
        
        return pixel_values, target

class PlantDiseaseDETR:
    def __init__(
        self,
        num_classes: int,
        model_name: str = "facebook/detr-resnet-50",
        device: str = 'auto',
        img_size: int = 800
    ):
        """
        Initialize DETR model for plant disease detection
        
        Args:
            num_classes: Number of disease classes
            model_name: Pretrained DETR model name
            device: Device to use
            img_size: Input image size
        """
        self.num_classes = num_classes
        self.model_name = model_name
        self.img_size = img_size
        
        # Determine device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🔧 Initializing DETR model: {model_name}")
        print(f"💻 Using device: {self.device}")
        
        # Load processor
        self.processor = DetrImageProcessor.from_pretrained(model_name)
        
        # Load model
        self.model = DetrForObjectDetection.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )
        
        self.model.to(self.device)
        
        print(f"✅ Model loaded successfully")
        print(f"📊 Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def create_dataloaders(
        self,
        train_image_dir: str,
        train_ann_dir: str,
        val_image_dir: str,
        val_ann_dir: str,
        class_names: List[str],
        batch_size: int = 4,
        num_workers: int = 4
    ):
        """Create training and validation dataloaders"""
        
        train_dataset = PlantDiseaseDataset(
            train_image_dir,
            train_ann_dir,
            self.processor,
            class_names,
            augment=True
        )
        
        val_dataset = PlantDiseaseDataset(
            val_image_dir,
            val_ann_dir,
            self.processor,
            class_names,
            augment=False
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=self.collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=self.collate_fn
        )
        
        return train_loader, val_loader
    
    @staticmethod
    def collate_fn(batch):
        """Custom collate function for batching"""
        pixel_values = torch.stack([item[0] for item in batch])
        labels = [item[1] for item in batch]
        return pixel_values, labels
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        learning_rate: float = 1e-5,
        output_dir: str = 'models/checkpoints/detr',
        save_steps: int = 500,
        eval_steps: int = 500
    ):
        """
        Train DETR model
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            epochs: Number of training epochs
            learning_rate: Learning rate
            output_dir: Directory to save checkpoints
            save_steps: Save checkpoint every N steps
            eval_steps: Evaluate every N steps
        """
        print("\n" + "=" * 60)
        print("Starting DETR Training")
        print("=" * 60)
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4
        )
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs * len(train_loader)
        )
        
        best_loss = float('inf')
        global_step = 0
        
        for epoch in range(epochs):
            print(f"\n📅 Epoch {epoch + 1}/{epochs}")
            
            # Training
            self.model.train()
            train_loss = 0
            
            pbar = tqdm(train_loader, desc="Training")
            for batch_idx, (pixel_values, targets) in enumerate(pbar):
                pixel_values = pixel_values.to(self.device)
                
                # Move targets to device
                targets = [{k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                           for k, v in t.items()} for t in targets]
                
                # Forward pass
                outputs = self.model(pixel_values=pixel_values, labels=targets)
                loss = outputs.loss
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
                global_step += 1
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
                # Save checkpoint
                if global_step % save_steps == 0:
                    checkpoint_path = output_dir / f'checkpoint-{global_step}.pt'
                    self.save_checkpoint(checkpoint_path, epoch, global_step, optimizer)
                
                # Evaluate
                if global_step % eval_steps == 0:
                    val_loss = self.evaluate(val_loader)
                    print(f"\n📊 Step {global_step} - Val Loss: {val_loss:.4f}")
                    
                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_path = output_dir / 'best_model.pt'
                        self.save_checkpoint(best_path, epoch, global_step, optimizer)
                        print(f"✅ Saved best model (loss: {best_loss:.4f})")
                    
                    self.model.train()
            
            avg_train_loss = train_loss / len(train_loader)
            print(f"📈 Epoch {epoch + 1} - Avg Train Loss: {avg_train_loss:.4f}")
        
        print("\n" + "=" * 60)
        print("✅ Training Complete!")
        print("=" * 60)
    
    def evaluate(self, dataloader: DataLoader):
        """Evaluate model on validation set"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for pixel_values, targets in dataloader:
                pixel_values = pixel_values.to(self.device)
                targets = [{k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                           for k, v in t.items()} for t in targets]
                
                outputs = self.model(pixel_values=pixel_values, labels=targets)
                total_loss += outputs.loss.item()
        
        return total_loss / len(dataloader)
    
    def predict(
        self,
        image_path: str,
        threshold: float = 0.5
    ):
        """
        Make predictions on an image
        
        Args:
            image_path: Path to image
            threshold: Confidence threshold
        
        Returns:
            Predictions dictionary
        """
        self.model.eval()
        
        # Load and process image
        image = Image.open(image_path).convert('RGB')
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Post-process predictions
        target_sizes = torch.tensor([image.size[::-1]]).to(self.device)
        results = self.processor.post_process_object_detection(
            outputs,
            threshold=threshold,
            target_sizes=target_sizes
        )[0]
        
        return {
            'boxes': results['boxes'].cpu().numpy(),
            'scores': results['scores'].cpu().numpy(),
            'labels': results['labels'].cpu().numpy()
        }
    
    def save_checkpoint(self, path: Path, epoch: int, step: int, optimizer):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: Path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded checkpoint from step {checkpoint['step']}")

def main():
    """Example usage"""
    print("=" * 60)
    print("Plant Disease Detection - DETR Model")
    print("=" * 60)
    
    # Example: Initialize model
    num_classes = 38  # Adjust based on your dataset
    
    model = PlantDiseaseDETR(
        num_classes=num_classes,
        model_name="facebook/detr-resnet-50",
        device='auto'
    )
    
    print("\n💡 DETR model is ready for training")
    print("Note: DETR requires more computational resources than YOLO")
    print("Recommended: Start with YOLO for faster iteration")

if __name__ == "__main__":
    main()
