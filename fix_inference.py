# Save as: fix_inference.py
import sys
from pathlib import Path

# Read the inference.py file
inference_file = Path("inference.py")
content = inference_file.read_text(encoding='utf-8')

# Fix the file writing to use utf-8 encoding
old_code = "with open(output_path, 'w') as f:"
new_code = "with open(output_path, 'w', encoding='utf-8') as f:"

if old_code in content:
    content = content.replace(old_code, new_code)
    inference_file.write_text(content, encoding='utf-8')
    print("✅ Fixed encoding issue in inference.py")
else:
    print("⚠️ Pattern not found, file may already be fixed")