#!/usr/bin/env python3
"""
Script to create the project directory structure
"""
import os

def create_project_structure():
    """Create all necessary directories for the project"""
    
    directories = [
        "data/raw/plantvillage",
        "data/raw/kaggle",
        "data/processed/train/images",
        "data/processed/train/labels",
        "data/processed/val/images",
        "data/processed/val/labels",
        "data/processed/test/images",
        "data/processed/test/labels",
        "models/checkpoints",
        "models/best",
        "outputs/predictions",
        "outputs/visualizations",
        "outputs/metrics",
        "configs",
        "src/data",
        "src/models",
        "src/training",
        "src/evaluation",
        "src/utils",
        "notebooks",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created: {directory}")
    
    # Create __init__.py files for Python packages
    src_dirs = ["src", "src/data", "src/models", "src/training", "src/evaluation", "src/utils"]
    for src_dir in src_dirs:
        init_file = os.path.join(src_dir, "__init__.py")
        with open(init_file, "w") as f:
            f.write(f"# {src_dir} module\n")
        print(f"✓ Created: {init_file}")
    
    print("\n✅ Project structure created successfully!")

if __name__ == "__main__":
    create_project_structure()
