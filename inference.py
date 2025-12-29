#!/usr/bin/env python3
"""
Inference script for plant disease detection
Make predictions on images, videos, or webcam
"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))

from src.models.yolo_model import PlantDiseaseYOLO

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Run inference on plant images')
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model weights'
    )
    
    parser.add_argument(
        '--source',
        type=str,
        required=True,
        help='Image file, directory, video file, or 0 for webcam'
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
        default=0.45,
        help='IoU threshold for NMS'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/predictions',
        help='Directory to save predictions'
    )
    
    parser.add_argument(
        '--save-txt',
        action='store_true',
        help='Save results in txt format'
    )
    
    parser.add_argument(
        '--save-conf',
        action='store_true',
        help='Save confidence scores'
    )
    
    parser.add_argument(
        '--show',
        action='store_true',
        help='Display results'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Device to use (cuda, cpu, or auto)'
    )
    
    return parser.parse_args()

def draw_predictions(image, results, class_names):
    """
    Draw bounding boxes and labels on image
    
    Args:
        image: Input image
        results: Prediction results
        class_names: List of class names
    
    Returns:
        Image with drawn predictions
    """
    img = image.copy()
    
    for result in results:
        boxes = result.boxes
        
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Get class and confidence
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            # Draw box
            color = (0, 255, 0)  # Green
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_names[class_id]} {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(
                img,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            cv2.putText(
                img,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )
    
    return img

def get_disease_info(class_name):
    """
    Get information about detected disease
    
    Args:
        class_name: Name of the disease class
    
    Returns:
        Dictionary with disease information
    """
    # Example disease information database
    disease_db = {
        'tomato_late_blight': {
            'severity': 'High',
            'symptoms': 'Water-soaked lesions on leaves, white fungal growth',
            'treatment': 'Remove affected parts, apply copper-based fungicide',
            'prevention': 'Ensure good air circulation, avoid overhead watering'
        },
        'tomato_early_blight': {
            'severity': 'Medium',
            'symptoms': 'Dark spots with concentric rings on lower leaves',
            'treatment': 'Remove infected leaves, apply fungicide',
            'prevention': 'Crop rotation, mulching, proper spacing'
        },
        'healthy': {
            'severity': 'None',
            'symptoms': 'No visible symptoms',
            'treatment': 'No treatment needed',
            'prevention': 'Continue regular maintenance'
        }
    }
    
    # Normalize class name
    normalized_name = class_name.lower().replace(' ', '_')
    
    return disease_db.get(normalized_name, {
        'severity': 'Unknown',
        'symptoms': 'Information not available',
        'treatment': 'Consult agricultural expert',
        'prevention': 'Regular monitoring recommended'
    })

def generate_report(results, class_names, output_path):
    """
    Generate detailed prediction report
    
    Args:
        results: Prediction results
        class_names: List of class names
        output_path: Path to save report
    """
    report = []
    report.append("=" * 70)
    report.append("PLANT DISEASE DETECTION REPORT")
    report.append("=" * 70)
    report.append("")
    
    detection_count = {}
    
    for result in results:
        boxes = result.boxes
        
        for box in boxes:
            class_id = int(box.cls[0])
            class_name = class_names[class_id]
            confidence = float(box.conf[0])
            
            if class_name not in detection_count:
                detection_count[class_name] = []
            detection_count[class_name].append(confidence)
    
    report.append("🔍 DETECTION SUMMARY:")
    report.append("")
    
    for class_name, confidences in detection_count.items():
        count = len(confidences)
        avg_conf = np.mean(confidences)
        
        report.append(f"  Disease: {class_name}")
        report.append(f"  Count: {count}")
        report.append(f"  Average Confidence: {avg_conf:.2%}")
        report.append("")
        
        # Get disease information
        disease_info = get_disease_info(class_name)
        report.append(f"  Severity: {disease_info['severity']}")
        report.append(f"  Symptoms: {disease_info['symptoms']}")
        report.append(f"  Treatment: {disease_info['treatment']}")
        report.append(f"  Prevention: {disease_info['prevention']}")
        report.append("")
        report.append("-" * 70)
        report.append("")
    
    report.append("=" * 70)
    
    report_text = "\n".join(report)
    
    # Save report
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(report_text)

def main():
    """Main inference function"""
    args = parse_args()
    
    print("\n" + "=" * 70)
    print("🌱 Plant Disease Detection - Inference")
    print("=" * 70)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"\n📦 Loading model from {args.model}...")
    model = PlantDiseaseYOLO(device=args.device)
    model.load_weights(args.model)
    
    # Get class names from model
    class_names = model.model.names
    
    print(f"✅ Model loaded successfully")
    print(f"📊 Number of classes: {len(class_names)}")
    
    # Run inference
    print(f"\n🔍 Running inference on {args.source}...")
    
    results = model.predict(
        source=args.source,
        conf=args.conf_threshold,
        iou=args.iou_threshold,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=str(output_dir),
        name='predict'
    )
    
    # Generate report if source is an image
    source_path = Path(args.source)
    if source_path.is_file() and source_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
        report_path = output_dir / 'predict' / 'report.txt'
        generate_report(results, class_names, report_path)
        print(f"\n📄 Report saved to {report_path}")
    
    print(f"\n✅ Inference complete! Results saved to {output_dir}/predict")
    
    # Show results if requested
    if args.show and source_path.is_file():
        print("\n👁️  Displaying results (press any key to close)...")
        
        # Read original image
        image = cv2.imread(str(source_path))
        
        # Draw predictions
        annotated = draw_predictions(image, results, class_names)
        
        # Display
        cv2.imshow('Plant Disease Detection', annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
