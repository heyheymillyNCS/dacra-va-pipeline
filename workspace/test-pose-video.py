import os
from collections import Counter, deque

import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ultralytics import YOLO

try:
    import cv2
except Exception:
    cv2 = None


CONF_THRESH = 0.4
SMOOTH_WINDOW = 9
TRACK_MAX_DIST = 60

#This is the guard clause; prevents the rest of the function from running when the inputs are incomplete or missing
def classify_pose(kpts_xy, kpts_conf, conf_thresh=CONF_THRESH):
    if kpts_xy is None or kpts_conf is None:
        return "unknown"

    def get_point(idx):
        return kpts_xy[idx] if kpts_conf[idx] > conf_thresh else None

    left_shoulder = get_point(5)
    right_shoulder = get_point(6)
    left_hip = get_point(11)
    right_hip = get_point(12)
    left_knee = get_point(13)
    right_knee = get_point(14)

    if left_hip is None or right_hip is None or left_knee is None or right_knee is None:
        return "unknown"

    hip_x = (left_hip[0] + right_hip[0]) / 2.0
    hip_y = (left_hip[1] + right_hip[1]) / 2.0
    knee_y = (left_knee[1] + right_knee[1]) / 2.0

    if left_shoulder is None or right_shoulder is None:
        return "unknown"

    shoulder_x = (left_shoulder[0] + right_shoulder[0]) / 2.0
    shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2.0

    torso_len = max(abs(shoulder_y - hip_y), 1.0)
    body_height = abs(shoulder_y - hip_y)
    body_width = abs(shoulder_x - hip_x)

    if abs(shoulder_y - hip_y) / torso_len < 0.15 and body_width > body_height * 1.2:
        return "lying"

    if abs(hip_y - knee_y) / torso_len < 0.2:
        return "sitting"

    if (hip_y - shoulder_y) / torso_len > 0.7 and (knee_y - hip_y) / torso_len > 0.5:
        return "standing"

    return "unknown"


def majority_label(history):
    counts = Counter(label for label in history if label != "unknown")
    if not counts:
        return "unknown"
    return counts.most_common(1)[0][0]


def main():
    here = os.path.dirname(__file__)
    video_path = os.path.join(here, "datasets", "Office", "video (6).avi")
    if not os.path.exists(video_path):
        raise SystemExit(f"Video not found: {video_path}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    model_path = os.environ.get("POSE_MODEL_PATH", "yolov8m-pose.pt")
    print(f"Loading pose model: {model_path}")
    model = YOLO(model_path)
    model.to(device)

    if cv2 is None:
        raise SystemExit("OpenCV is required for video reading in this script.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Error: could not open video: {video_path}")

    plt.figure(figsize=(10, 6))
    plt.ion()

    frame_count = 0
    track_histories = {}
    prev_centers = {}
    next_track_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = model(frame, device=device, verbose=False)
        result = results[0]

        plt.cla()
        plt.imshow(frame_rgb)
        plt.axis("off")

        if result.boxes is not None and result.keypoints is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            kpts_xy = result.keypoints.xy.cpu().numpy()
            kpts_conf = result.keypoints.conf.cpu().numpy()

            current_centers = []
            for i in range(min(len(boxes), len(kpts_xy))):
                x1, y1, x2, y2 = boxes[i]
                current_centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))

            assigned_ids = {}
            used_prev = set()
            for i, center in enumerate(current_centers):
                best_id = None
                best_dist = None
                for tid, prev_center in prev_centers.items():
                    if tid in used_prev:
                        continue
                    dx = center[0] - prev_center[0]
                    dy = center[1] - prev_center[1]
                    dist = (dx * dx + dy * dy) ** 0.5
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_id = tid
                if best_dist is not None and best_dist <= TRACK_MAX_DIST:
                    assigned_ids[i] = best_id
                    used_prev.add(best_id)
                else:
                    assigned_ids[i] = next_track_id
                    track_histories[next_track_id] = deque(maxlen=SMOOTH_WINDOW)
                    next_track_id += 1

            new_prev_centers = {}
            for i in range(min(len(boxes), len(kpts_xy))):
                x1, y1, x2, y2 = boxes[i]
                label = classify_pose(kpts_xy[i], kpts_conf[i])

                track_id = assigned_ids.get(i)
                if track_id is not None:
                    track_histories[track_id].append(label)
                    label = majority_label(track_histories[track_id])
                    new_prev_centers[track_id] = current_centers[i]

                rect = Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    linewidth=2,
                    edgecolor="lime",
                )
                plt.gca().add_patch(rect)
                plt.text(
                    x1,
                    max(y1 - 6, 0),
                    label,
                    color="lime",
                    fontsize=10,
                    bbox=dict(facecolor="black", alpha=0.4, pad=1),
                )

            prev_centers = new_prev_centers

        plt.title(f"Frame {frame_count}")
        plt.show(block=False)
        plt.pause(0.05)

        frame_count += 1
        if frame_count >= 300:
            break

    cap.release()
    plt.close()


if __name__ == "__main__":
    main()