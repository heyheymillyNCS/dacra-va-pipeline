import os
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt

# Check CUDA availability
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")

# Load pose model (uses yolov8m-pose.pt if available)
print("Loading pose model...")
model = YOLO('yolov8m-pose.pt')

# Move to GPU
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model.to(device)
print(f"Model device: {device}")

# Use test image from workspace
here = os.path.dirname(__file__)
image_path = os.path.join(here, 'test-person.jpg')

if not os.path.exists(image_path):
    print(f"Error: Test image not found at {image_path}")
    exit(1)
print(f"Testing pose detection on: {image_path}")

# Run pose detection
results = model(image_path, device=device, verbose=False)

print(f"\nResults for test-person.jpg:")
if results[0].keypoints is not None:
    keypoints = results[0].keypoints.xy  # Get x, y coordinates (drops confidence temporarily)
    conf = results[0].keypoints.conf  # Get confidence separately
    num_people = keypoints.shape[0]
    print(f"  People detected: {num_people}")
    print(f"  Keypoints shape: {keypoints.shape}, Confidence shape: {conf.shape}")
    if num_people > 0:
        print(f"  First person keypoints (first 5):")
        first_person_xy = keypoints[0].cpu().numpy() if hasattr(keypoints[0], 'cpu') else keypoints[0]
        first_person_conf = conf[0].cpu().numpy() if hasattr(conf[0], 'cpu') else conf[0]
        for i in range(min(5, len(first_person_xy))):
            x, y = first_person_xy[i]
            c = first_person_conf[i]
            print(f"    Keypoint {i}: x={x:.1f}, y={y:.1f}, conf={c:.2f}")
else:
    print("  No keypoints detected")

# Display image with pose annotations
print("\nDisplaying image with pose keypoints...")
annotated = results[0].plot()  # YOLO applies poses visualization
plt.figure(figsize=(12, 8))
plt.imshow(annotated)
plt.axis('off')
plt.title(f"Pose Detection: test-person.jpg")
plt.tight_layout()
plt.show()
