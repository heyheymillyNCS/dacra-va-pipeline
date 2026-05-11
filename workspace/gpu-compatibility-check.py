import os
import torch
from ultralytics import YOLO

# Prefer YOLOv11 weights when available, otherwise fall back to YOLOv8
here = os.path.dirname(__file__)
preferred = os.path.join(here, 'yolov11m.pt')
fallback = os.path.join(here, 'yolov8m.pt')
model_path = os.environ.get('MODEL_PATH') or (preferred if os.path.exists(preferred) else fallback)
if not os.path.exists(model_path):
	print(f"Warning: model not found: {model_path}. Download yolov11 weights or set MODEL_PATH environment variable.")
model = YOLO(model_path)

# Get model details
print(model)  # Display model information, including architecture and input size

# Example: Checking the input size and layers
# Move model to CPU/GPU appropriately if needed (model.to(device))
sample_image = torch.rand(1, 3, 640, 640)  # Simulating an image of size 640x640
output = model(sample_image)

# Check the output of the model (this will give you the inference result, not input size)
print(output)