from ultralytics import YOLO

# Load the model (make sure the path is correct)
import os

# Prefer YOLOv11 weights when available, otherwise fall back to YOLOv8
here = os.path.dirname(__file__)
preferred = os.path.join(here, 'yolov11m.pt')
fallback = os.path.join(here, 'yolov8m.pt')
model_path = os.environ.get('MODEL_PATH') or (preferred if os.path.exists(preferred) else fallback)
if not os.path.exists(model_path):
	print(f"Warning: model not found: {model_path}. Download yolov11 weights or set MODEL_PATH.")
model = YOLO(model_path)  # Correct path to your model file

# Test with a sample image
image_path = '/home/ubuntu/dacra_milton/workspace/test-person.jpg'  # Provide the correct path to your test image
results = model(image_path)

# Plot results on the image
results[0].plot()  # This will plot the detection results on the image

# If you'd like to save the results (image with bounding boxes), use:
results[0].save()  # This will save the result image with bounding boxes
