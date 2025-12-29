#!/usr/bin/env python3
"""
Evaluation script for plant disease detection models
Calculates AP50, IoU, precision, recall, and generates visualizations
"""
import argparse
import sys
from pathlib import Path
import yaml
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
from collections import defaultdict

sys.path.append(str(Path(__file__).parent))

from src.models.yolo_model import PlantDiseaseYOLO
from src.models.detr_model import PlantDiseaseDETR

class Evaluator:
    def __init__(self, iou_threshold=0.5):
        """
        Initialize evaluator
        
        Args:
            iou_threshold: IoU threshold for matching predictions with ground truth
        """
        self.iou_threshold = iou_threshold
        self.results = defaultdict(list)
    
    @staticmethod
    def calculate_iou(box1, box2):
        """
        Calculate IoU between two boxes
        
        Args:
            box1: [x1, y1, x2, y2]
            box2: [x1, y1, x2, y2]
        
        Returns:
            IoU score
        """
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
        
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union_area = box1_area + box2_area - inter_area
        
        iou = inter_area / union_area if union_area > 0 else 0
        
        return iou
    
    def calculate_ap(self, precisions, recalls):
        """
        Calculate Average Precision using 11-point interpolation
        
        Args:
            precisions: List of precision values
            recalls: List of recall values
        
        Returns:
            Average Precision
        """
        # Sort by recall
        sorted_indices = np.argsort(recalls)
        precisions = np.array(precisions)[sorted_indices]
        recalls = np.array(recalls)[sorted_indices]
        
        # Add sentinel values
        precisions = np.concatenate(([0], precisions, [0]))
        recalls = np.concatenate(([0], recalls, [1]))
        
        # Compute maximum precision for each recall level
        for i in range(len(precisions) - 2, -1, -1):
            precisions[i] = max(precisions[i], precisions[i + 1])
        
        # Calculate AP using 11-point interpolation
        ap = 0
        for recall_threshold in np.linspace(0, 1, 11):
            idx = np.where(recalls >= recall_threshold)[0]
            if len(idx) > 0:
                ap += precisions[idx[0]]
        
        ap /= 11
        
        return ap
    
    def evaluate_predictions(self, predictions, ground_truths, class_names):
        """
        Evaluate predictions against ground truth
        
        Args:
            predictions: List of prediction dictionaries
            ground_truths: List of ground truth dictionaries
            class_names: List of class names
        
        Returns:
            Evaluation metrics dictionary
        """
        metrics = {
            'per_class_ap': {},
            'mean_ap_50': 0,
            'precision': 0,
            'recall': 0,
            'iou_scores': []
        }
        
        all_precisions = []
        all_recalls = []
        
        for class_id, class_name in enumerate(class_names):
            class_predictions = []
            class_ground_truths = []
            
            # Collect predictions and ground truths for this class
            for pred in predictions:
                if pred['class_id'] == class_id:
                    class_predictions.append(pred)
            
            for gt in ground_truths:
                if gt['class_id'] == class_id:
                    class_ground_truths.append(gt)
            
            if len(class_ground_truths) == 0:
                continue
            
            # Sort predictions by confidence
            class_predictions = sorted(class_predictions, key=lambda x: x['confidence'], reverse=True)
            
            # Match predictions with ground truths
            true_positives = np.zeros(len(class_predictions))
            false_positives = np.zeros(len(class_predictions))
            
            matched_gts = set()
            
            for pred_idx, pred in enumerate(class_predictions):
                max_iou = 0
                max_gt_idx = -1
                
                for gt_idx, gt in enumerate(class_ground_truths):
                    if gt_idx in matched_gts:
                        continue
                    
                    iou = self.calculate_iou(pred['bbox'], gt['bbox'])
                    
                    if iou > max_iou:
                        max_iou = iou
                        max_gt_idx = gt_idx
                
                if max_iou >= self.iou_threshold:
                    true_positives[pred_idx] = 1
                    matched_gts.add(max_gt_idx)
                    metrics['iou_scores'].append(max_iou)
                else:
                    false_positives[pred_idx] = 1
            
            # Calculate precision and recall
            cumsum_tp = np.cumsum(true_positives)
            cumsum_fp = np.cumsum(false_positives)
            
            precisions = cumsum_tp / (cumsum_tp + cumsum_fp + 1e-8)
            recalls = cumsum_tp / len(class_ground_truths)
            
            # Calculate AP
            ap = self.calculate_ap(precisions.tolist(), recalls.tolist())
            metrics['per_class_ap'][class_name] = ap
            
            all_precisions.extend(precisions.tolist())
            all_recalls.extend(recalls.tolist())
        
        # Calculate overall metrics
        metrics['mean_ap_50'] = np.mean(list(metrics['per_class_ap'].values())) if metrics['per_class_ap'] else 0
        metrics['precision'] = np.mean(all_precisions) if all_precisions else 0
        metrics['recall'] = np.mean(all_recalls) if all_recalls else 0
        metrics['mean_iou'] = np.mean(metrics['iou_scores']) if metrics['iou_scores'] else 0
        
        return metrics
    
    def visualize_predictions(self, image_path, predictions, ground_truths, class_names, output_path):
        """
        Visualize predictions and ground truths on image
        
        Args:
            image_path: Path to image
            predictions: List of predictions
            ground_truths: List of ground truths
            class_names: List of class names
            output_path: Path to save visualization
        """
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Ground truth
        ax1.imshow(image)
        ax1.set_title('Ground Truth', fontsize=14, fontweight='bold')
        for gt in ground_truths:
            x1, y1, x2, y2 = gt['bbox']
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, color='green', linewidth=2
            )
            ax1.add_patch(rect)
            ax1.text(
                x1, y1 - 5,
                class_names[gt['class_id']],
                color='white', fontsize=10,
                bbox=dict(facecolor='green', alpha=0.7)
            )
        ax1.axis('off')
        
        # Predictions
        ax2.imshow(image)
        ax2.set_title('Predictions', fontsize=14, fontweight='bold')
        for pred in predictions:
            x1, y1, x2, y2 = pred['bbox']
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, color='red', linewidth=2
            )
            ax2.add_patch(rect)
            ax2.text(
                x1, y1 - 5,
                f"{class_names[pred['class_id']]} {pred['confidence']:.2f}",
                color='white', fontsize=10,
                bbox=dict(facecolor='red', alpha=0.7)
            )
        ax2.axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def generate_report(self, metrics, output_path):
        """Generate evaluation report"""
        report = []
        report.append("=" * 70)
        report.append("EVALUATION REPORT - Plant Disease Detection")
        report.append("=" * 70)
        report.append("")
        
        report.append("📊 Overall Metrics:")
        report.append(f"  Mean AP@50: {metrics['mean_ap_50']:.4f}")
        report.append(f"  Mean IoU: {metrics['mean_iou']:.4f}")
        report.append(f"  Precision: {metrics['precision']:.4f}")
        report.append(f"  Recall: {metrics['recall']:.4f}")
        report.append("")
        
        report.append("📈 Per-Class AP@50:")
        for class_name, ap in sorted(metrics['per_class_ap'].items(), key=lambda x: x[1], reverse=True):
            report.append(f"  {class_name:30s}: {ap:.4f}")
        
        report.append("")
        report.append("=" * 70)
        
        report_text = "\n".join(report)
        
        # Print to console
        print(report_text)
        
        # Save to file
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        return report_text

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate plant disease detection model')
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model weights'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to dataset YAML configuration'
    )
    
    parser.add_argument(
        '--split',
        type=str,
        default='test',
        choices=['train', 'val', 'test'],
        help='Dataset split to evaluate on'
    )
    
    parser.add_argument(
        '--conf-threshold',
        type=float,
        default=0.25,
        help='Confidence threshold for predictions'
    )
    
    parser.add_argument(
        '--iou-threshold',
        type=float,
        default=0.5,
        help='IoU threshold for matching'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/evaluation',
        help='Directory to save evaluation results'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate visualization images'
    )
    
    return parser.parse_args()

def main():
    """Main evaluation function"""
    args = parse_args()
    
    print("\n" + "=" * 70)
    print("🔍 Plant Disease Detection - Model Evaluation")
    print("=" * 70)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model (assuming YOLO for this example)
    model = PlantDiseaseYOLO()
    model.load_weights(args.model)
    
    # Validate
    results = model.validate(
        data_yaml=args.data,
        split=args.split,
        conf=args.conf_threshold,
        iou=args.iou_threshold
    )
    
    # Save results
    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump({
            'map50': float(results.box.map50),
            'map50_95': float(results.box.map),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
        }, f, indent=2)
    
    print(f"\n✅ Evaluation complete! Results saved to {output_dir}")

if __name__ == "__main__":
    main()
