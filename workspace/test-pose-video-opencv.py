import csv
import os
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import torch
from ultralytics import YOLO

try:
    import cv2
except Exception:
    cv2 = None


# =========================
# Basic settings
# =========================

CONF_THRESH = 0.4
SMOOTH_WINDOW = 9
TRACK_MAX_DIST = 60
BBOX_SMOOTH_WINDOW = 5
TILE_COLS = 3
WINDOW_PAD = 80

# =========================
# Distance settings
# =========================
# This is a rough distance estimate based on bbox height, not true real-world metres.
# It works like this:
# - A person who takes up more vertical space in the frame is likely nearer.
# - A person who takes up less vertical space in the frame is likely farther.
#
# You can tune these values based on your camera angle and test videos.
NEAR_PERSON_HEIGHT_RATIO = 0.45
MEDIUM_PERSON_HEIGHT_RATIO = 0.22


# =========================
# Motion settings
# =========================
# More stable motion detection:
# Movement is compared against the person's bounding box height.
# Hysteresis is used to reduce flickering between slight_motion and moving.

MOTION_WINDOW = 20

MOTIONLESS_THRESH_RATIO = 0.010

# Hysteresis thresholds:
# To become moving, motion must pass the higher enter threshold.
# To stop being moving, motion must fall below the lower exit threshold.
MOVING_ENTER_THRESH_RATIO = 0.030
MOVING_EXIT_THRESH_RATIO = 0.018

MIN_MOTION_PX = 0.7

PERFORMANCE_LOG = "performance_log.csv"
PREDICTION_LOG = "prediction_log.csv"

STGCN_SEQUENCE_LENGTH = 16
STGCN_USE_CONFIDENCE = True
STGCN_DEFAULT_SAVE_DIR = ""

# Hybrid Faint Detection Pipeline Settings
PIPELINE_STAGE_V2 = "v2"  # ST-GCN while moving
PIPELINE_STAGE_V1 = "v1"  # Heuristic verification after stopping
DEFAULT_PIPELINE_STAGE = PIPELINE_STAGE_V2
ROBOT_MOVING = True  # Simulate robot movement state
LYING_DETECTED = False
STOPPED_AT_FRAME = None
MOTION_CHECK_FRAMES = 30  # Frames to check motion after stopping


def now_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def init_logs():
    performance_file = open(PERFORMANCE_LOG, "w", newline="")
    prediction_file = open(PREDICTION_LOG, "w", newline="")

    performance_writer = csv.writer(performance_file)
    prediction_writer = csv.writer(prediction_file)

    performance_writer.writerow([
        "timestamp",
        "stream_id",
        "video_name",
        "frame_number",
        "decode_time_ms",
        "gmc_time_ms",
        "inference_time_ms",
        "postprocess_time_ms",
        "total_frame_time_ms",
        "fps",
        "people_detected",
        "latency_ms",
        "mode",
    ])

    prediction_writer.writerow([
        "timestamp",
        "stream_id",
        "video_name",
        "frame_number",
        "person_id",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "confidence",
        "bbox_height_px",
        "bbox_height_ratio",
        "distance_category",
        "keypoints_detected",
        "camera_motion",
        "camera_motion_score",
        "camera_shift_x",
        "camera_shift_y",
        "camera_shift_magnitude",
        "gmc_status",
        "gmc_points",
        "person_motion",
        "raw_person_motion_px",
        "corrected_person_motion_px",
        "person_motion_px",
        "person_motion_ratio",
        "stgcn_sequence_ready",
        "stgcn_tensor_shape",
        "stgcn_saved_path",
        "stgcn_action_class",
        "faint_class",
    ])

    return performance_file, prediction_file, performance_writer, prediction_writer


def count_keypoints_detected(kpts_conf, conf_thresh=CONF_THRESH):
    if kpts_conf is None:
        return 0
    return int(sum(1 for conf in kpts_conf if conf > conf_thresh))


def average_bbox(box_history):
    """
    Average recent bounding boxes to reduce visual jitter.

    Each box is [x1, y1, x2, y2].
    """
    if not box_history:
        return None

    avg_x1 = sum(box[0] for box in box_history) / len(box_history)
    avg_y1 = sum(box[1] for box in box_history) / len(box_history)
    avg_x2 = sum(box[2] for box in box_history) / len(box_history)
    avg_y2 = sum(box[3] for box in box_history) / len(box_history)

    return [avg_x1, avg_y1, avg_x2, avg_y2]


def classify_distance_category(box_xyxy, frame_shape):
    """
    Estimate a rough distance category using bbox height relative to frame height.

    Important:
    This does NOT calculate true real-world distance in metres.
    It only gives a useful near/medium/far estimate for comparison, logging,
    alert prioritisation, and camera placement analysis.
    """
    if box_xyxy is None or frame_shape is None:
        return "unknown", 0.0, 0.0

    frame_h = float(frame_shape[0]) if len(frame_shape) >= 1 else 0.0
    if frame_h <= 0:
        return "unknown", 0.0, 0.0

    x1, y1, x2, y2 = box_xyxy
    bbox_height_px = max(float(y2 - y1), 0.0)
    bbox_height_ratio = bbox_height_px / frame_h

    if bbox_height_ratio >= NEAR_PERSON_HEIGHT_RATIO:
        return "near", bbox_height_px, bbox_height_ratio

    if bbox_height_ratio >= MEDIUM_PERSON_HEIGHT_RATIO:
        return "medium", bbox_height_px, bbox_height_ratio

    if bbox_height_ratio > 0:
        return "far", bbox_height_px, bbox_height_ratio

    return "unknown", bbox_height_px, bbox_height_ratio



def calculate_center_displacement(prev_center, current_center):
    """
    Return raw dx/dy movement between previous and current bbox centre.
    """
    if prev_center is None or current_center is None:
        return None, None

    dx = current_center[0] - prev_center[0]
    dy = current_center[1] - prev_center[1]
    return float(dx), float(dy)


def magnitude_from_dxdy(dx, dy):
    """
    Convert dx/dy movement into pixel magnitude.
    """
    if dx is None or dy is None:
        return None

    return float((dx * dx + dy * dy) ** 0.5)


def calculate_person_motion(prev_center, current_center):
    """
    Calculate raw pixel movement between previous and current bbox centre.
    """
    dx, dy = calculate_center_displacement(prev_center, current_center)
    return magnitude_from_dxdy(dx, dy)


def calculate_motion_ratio(motion_px, box_xyxy):
    """
    Convert pixel movement into movement relative to bbox height.

    This is better than fixed pixel thresholds because a far-away person
    may move only a few pixels, while a close-up person may naturally have
    larger pixel movement.
    """
    if box_xyxy is None:
        return 0.0

    x1, y1, x2, y2 = box_xyxy
    box_h = max(float(y2 - y1), 1.0)

    return float(motion_px / box_h)


def classify_person_motion(avg_motion_ratio, previous_motion="unknown"):
    """
    Classify person movement using hysteresis.

    This reduces flickering between slight_motion and moving.

    Logic:
    - Very low motion is motionless.
    - If the person was already moving, keep them moving unless motion drops clearly.
    - If the person was not moving, require a stronger threshold to enter moving.
    """

    if avg_motion_ratio < MOTIONLESS_THRESH_RATIO:
        return "motionless"

    if previous_motion == "moving":
        if avg_motion_ratio >= MOVING_EXIT_THRESH_RATIO:
            return "moving"
        return "slight_motion"

    if avg_motion_ratio >= MOVING_ENTER_THRESH_RATIO:
        return "moving"

    return "slight_motion"


def normalize_keypoints_for_stgcn(
    kpts_xy,
    kpts_conf,
    frame_shape,
    conf_thresh=CONF_THRESH,
    include_confidence=STGCN_USE_CONFIDENCE,
):
    """
    Normalize YOLO keypoints for ST-GCN input.

    Returns a NumPy array with shape [num_keypoints, 2] or [num_keypoints, 3].
    """
    if kpts_xy is None or kpts_conf is None or frame_shape is None:
        return None

    h = float(frame_shape[0]) if len(frame_shape) >= 1 else 0.0
    w = float(frame_shape[1]) if len(frame_shape) >= 2 else 0.0

    if h <= 0 or w <= 0:
        raise ValueError("Invalid frame_shape for ST-GCN normalization")

    normalized = []
    for point, conf in zip(kpts_xy, kpts_conf):
        x = float(point[0])
        y = float(point[1])
        if float(conf) > conf_thresh:
            x_norm = x / w
            y_norm = y / h
            if include_confidence:
                normalized.append([x_norm, y_norm, float(conf)])
            else:
                normalized.append([x_norm, y_norm])
        else:
            if include_confidence:
                normalized.append([0.0, 0.0, 0.0])
            else:
                normalized.append([0.0, 0.0])

    return np.asarray(normalized, dtype=np.float32)


def build_stgcn_tensor(sequence, include_confidence=STGCN_USE_CONFIDENCE):
    """
    Convert a list of normalized keypoint frames into an ST-GCN tensor.

    Returns [frames, keypoints, channels].
    """
    if not sequence:
        return None

    tensor = np.stack(sequence, axis=0).astype(np.float32)
    return tensor


def load_stgcn_model(model_path=None):
    """
    Placeholder for loading ST-GCN model.
    Replace with actual model loading code.
    """
    if model_path is None:
        model_path = "stgcn_model.pth"  # Default path

    # Example: Load a PyTorch model
    # model = torch.load(model_path)
    # model.eval()
    # return model

    print(f"ST-GCN model loading placeholder: {model_path}")
    return None  # Return actual model when available


def save_stgcn_sequence_tensor(stgcn_tensor, track_id, stream_idx, frame_number, save_dir):
    if not save_dir or stgcn_tensor is None:
        return None

    os.makedirs(save_dir, exist_ok=True)
    filename = f"stream{stream_idx + 1}_track{track_id}_frame{frame_number}_stgcn.npz"
    path = os.path.join(save_dir, filename)
    np.savez_compressed(path, stgcn_tensor=stgcn_tensor)
    return path


def classify_action_with_stgcn(stgcn_tensor, stgcn_model):
    """
    Placeholder for ST-GCN inference.
    Replace with actual inference code.
    Returns action class: 'standing', 'sitting', 'lying', etc.
    """
    if stgcn_model is None or stgcn_tensor is None:
        return "unknown"

    # Example inference:
    # with torch.no_grad():
    #     input_tensor = torch.from_numpy(stgcn_tensor).unsqueeze(0)  # Add batch dim
    #     outputs = stgcn_model(input_tensor)
    #     predicted = torch.argmax(outputs, dim=1)
    #     action_classes = ['standing', 'sitting', 'lying', ...]
    #     return action_classes[predicted.item()]

    # Placeholder: Simulate classification based on tensor shape
    if stgcn_tensor.shape[0] >= 16:  # Full sequence
        return "lying"  # Simulate detection for demo
    return "standing"


def draw_detections(
    frame,
    boxes,
    box_confs,
    kpts_xy,
    kpts_conf,
    motion_histories,
    motion_label_histories,
    bbox_histories,
    prev_centers,
    next_track_id,
    is_new_result,
    person_sequences,
    frame_shape,
    stream_idx,
    frame_number,
    stgcn_sequence_length,
    stgcn_use_confidence,
    stgcn_save_dir,
    stgcn_model,
    pipeline_stage,
    robot_moving,
    lying_detected,
    stopped_at_frame,
    motion_check_frames,
):
    prediction_rows = []

    if boxes is None or kpts_xy is None or kpts_conf is None:
        return prev_centers, next_track_id, prediction_rows

    detection_count = min(len(boxes), len(kpts_xy))

    current_centers = []
    for i in range(detection_count):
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
            motion_histories[next_track_id] = deque(maxlen=MOTION_WINDOW)
            motion_label_histories[next_track_id] = "unknown"
            bbox_histories[next_track_id] = deque(maxlen=BBOX_SMOOTH_WINDOW)
            next_track_id += 1

    new_prev_centers = {}

    for i in range(detection_count):
        raw_x1, raw_y1, raw_x2, raw_y2 = boxes[i]

        # ST-GCN handles lying detection while moving. After stop, use motion only.
        label = "unknown"

        track_id = assigned_ids.get(i)
        current_center = current_centers[i]

        normalized_kpts = normalize_keypoints_for_stgcn(
            kpts_xy[i],
            kpts_conf[i],
            frame_shape,
            conf_thresh=CONF_THRESH,
            include_confidence=stgcn_use_confidence,
        )

        stgcn_sequence_ready = False
        stgcn_tensor_shape = None
        stgcn_saved_path = None

        if track_id is not None and normalized_kpts is not None:
            sequence = person_sequences.setdefault(track_id, deque(maxlen=stgcn_sequence_length))
            sequence.append(normalized_kpts)

            if len(sequence) == stgcn_sequence_length:
                stgcn_tensor = build_stgcn_tensor(
                    sequence,
                    include_confidence=stgcn_use_confidence,
                )
                stgcn_sequence_ready = True
                stgcn_tensor_shape = stgcn_tensor.shape

                if stgcn_save_dir:
                    stgcn_saved_path = save_stgcn_sequence_tensor(
                        stgcn_tensor,
                        track_id,
                        stream_idx,
                        frame_number,
                        stgcn_save_dir,
                    )

                # V2: ST-GCN Classification while robot is moving
                if pipeline_stage == PIPELINE_STAGE_V2 and robot_moving:
                    action_class = classify_action_with_stgcn(stgcn_tensor, stgcn_model)
                    if action_class == "lying":
                        lying_detected = True
                        robot_moving = False
                        pipeline_stage = PIPELINE_STAGE_V1
                        stopped_at_frame = frame_number
                        print(
                            f"Stream {stream_idx + 1}: Lying detected for track {track_id} at frame {frame_number}. "
                            "Stopping robot and switching pipeline to V1."
                        )
                    else:
                        lying_detected = False
                else:
                    action_class = "unknown"

                stgcn_action_class = action_class
                if stgcn_action_class != "unknown":
                    label = stgcn_action_class
            else:
                stgcn_action_class = "unknown"
        else:
            stgcn_action_class = "unknown"

        raw_person_motion_px = 0.0
        corrected_person_motion_px = 0.0
        person_motion_px = 0.0
        person_motion_ratio = 0.0
        avg_raw_person_motion_px = 0.0
        avg_corrected_person_motion_px = 0.0
        avg_person_motion_px = 0.0
        avg_person_motion_ratio = 0.0
        person_motion = "unknown"

        # These are the values that will be drawn/logged.
        # They start as the raw YOLO box, then become smoothed if history exists.
        x1, y1, x2, y2 = float(raw_x1), float(raw_y1), float(raw_x2), float(raw_y2)

        if track_id is not None:
            if track_id not in motion_histories:
                motion_histories[track_id] = deque(maxlen=MOTION_WINDOW)

            if track_id not in motion_label_histories:
                motion_label_histories[track_id] = "unknown"

            if track_id not in bbox_histories:
                bbox_histories[track_id] = deque(maxlen=BBOX_SMOOTH_WINDOW)

            prev_center = prev_centers.get(track_id)

            # IMPORTANT:
            # Only update motion history when YOLO result is fresh.
            # This prevents stale batch results from adding fake 0 movement.
            if is_new_result and prev_center is not None:
                    raw_motion = calculate_person_motion(prev_center, current_center)

                    if raw_motion is not None:
                        if raw_motion < MIN_MOTION_PX:
                            raw_motion = 0.0

                        raw_person_motion_px = raw_motion
                        corrected_person_motion_px = raw_motion

                        # Use raw motion for the actual movement label.
                        person_motion_px = raw_person_motion_px

                    motion_histories[track_id].append({
                        "raw_px": raw_person_motion_px,
                        "corrected_px": corrected_person_motion_px,
                        "px": person_motion_px,
                        "ratio": person_motion_ratio,
                    })

            if len(motion_histories[track_id]) > 0:
                avg_raw_person_motion_px = (
                    sum(item.get("raw_px", item["px"]) for item in motion_histories[track_id])
                    / len(motion_histories[track_id])
                )
                avg_corrected_person_motion_px = (
                    sum(item.get("corrected_px", item["px"]) for item in motion_histories[track_id])
                    / len(motion_histories[track_id])
                )
                avg_person_motion_px = (
                    sum(item["px"] for item in motion_histories[track_id])
                    / len(motion_histories[track_id])
                )
                avg_person_motion_ratio = (
                    sum(item["ratio"] for item in motion_histories[track_id])
                    / len(motion_histories[track_id])
                )

                previous_motion = motion_label_histories.get(track_id, "unknown")
                person_motion = classify_person_motion(avg_person_motion_ratio, previous_motion)
                motion_label_histories[track_id] = person_motion

            # V1: Heuristic verification after robot stops
            if pipeline_stage == PIPELINE_STAGE_V1 and not robot_moving and lying_detected:
                if stopped_at_frame is not None and (frame_number - stopped_at_frame) >= motion_check_frames:
                    if person_motion == "motionless":
                        faint_class = "fainted"
                        print(f"Stream {stream_idx + 1}: Person track {track_id} classified as fainted (motionless after {motion_check_frames} frames).")
                    else:
                        faint_class = "lying_moving"
                        print(f"Stream {stream_idx + 1}: Person track {track_id} is lying but moving.")
                else:
                    faint_class = "checking_motion"
            else:
                faint_class = "unknown"

            # =========================
            # BBox smoothing
            # =========================
            # Store only fresh YOLO boxes, not repeated stale boxes from batch mode.
            raw_box = [float(raw_x1), float(raw_y1), float(raw_x2), float(raw_y2)]

            if is_new_result:
                bbox_histories[track_id].append(raw_box)

            smoothed_box = average_bbox(bbox_histories[track_id])
            if smoothed_box is not None:
                x1, y1, x2, y2 = smoothed_box

            new_prev_centers[track_id] = current_center

        distance_category, bbox_height_px, bbox_height_ratio = classify_distance_category(
            [x1, y1, x2, y2],
            frame.shape,
        )

        confidence = ""
        if box_confs is not None and i < len(box_confs):
            confidence = float(box_confs[i])

        prediction_rows.append({
            "person_id": track_id if track_id is not None else i,
            "bbox_x1": float(x1),
            "bbox_y1": float(y1),
            "bbox_x2": float(x2),
            "bbox_y2": float(y2),
            "confidence": confidence,
            "bbox_height_px": bbox_height_px,
            "bbox_height_ratio": bbox_height_ratio,
            "distance_category": distance_category,
            "keypoints_detected": count_keypoints_detected(kpts_conf[i]),
            "person_motion": person_motion,
            "raw_person_motion_px": avg_raw_person_motion_px,
            "corrected_person_motion_px": avg_corrected_person_motion_px,
            "person_motion_px": avg_person_motion_px,
            "person_motion_ratio": avg_person_motion_ratio,
            "stgcn_sequence_ready": stgcn_sequence_ready,
            "stgcn_tensor_shape": stgcn_tensor_shape,
            "stgcn_saved_path": stgcn_saved_path,
            "stgcn_action_class": stgcn_action_class,
            "faint_class": faint_class,
        })

        display_label = f"{person_motion} | {distance_category} | {faint_class}"

        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            display_label,
            (int(x1), max(int(y1) - 6, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    return new_prev_centers, next_track_id, prediction_rows


def main():
    here = os.path.dirname(__file__)
    env_paths = os.environ.get("VIDEO_PATHS")

    if env_paths:
        video_paths = [p.strip() for p in env_paths.split(",") if p.strip()]
    else:
        video_paths = [

            os.path.join(here, "datasets", "Office", "video (5).avi"),
            
        ]

    if not video_paths:
        raise SystemExit("No video paths provided.")

    for path in video_paths:
        if not os.path.exists(path):
            raise SystemExit(f"Video not found: {path}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    model_path = os.environ.get("POSE_MODEL_PATH", "yolov8m-pose.pt")
    stgcn_sequence_length = int(os.environ.get("STGCN_SEQUENCE_LENGTH", STGCN_SEQUENCE_LENGTH))
    stgcn_use_confidence = os.environ.get("STGCN_USE_CONFIDENCE", "1") != "0"
    stgcn_save_dir = os.environ.get("STGCN_SAVE_DIR", STGCN_DEFAULT_SAVE_DIR)
    stgcn_model_path = os.environ.get("STGCN_MODEL_PATH", "stgcn_model.pth")
    pipeline_stage = os.environ.get("PIPELINE_STAGE", DEFAULT_PIPELINE_STAGE)

    print(f"Loading pose model: {model_path}")
    print(f"ST-GCN sequence length: {stgcn_sequence_length}")
    print(f"ST-GCN include confidence: {stgcn_use_confidence}")
    if stgcn_save_dir:
        print(f"ST-GCN sequences will be saved to: {stgcn_save_dir}")
    print(f"Pipeline stage: {pipeline_stage}")

    model = YOLO(model_path)
    model.to(device)

    stgcn_model = load_stgcn_model(stgcn_model_path)

    mode = os.environ.get("MODE", "batch").strip().lower()

    if mode not in {"batch", "multistream"}:
        raise SystemExit("MODE must be 'batch' or 'multistream'.")

    print(f"Inference mode: {mode}")

    if cv2 is None:
        raise SystemExit("OpenCV is required for video reading in this script.")

    caps = []
    wait_ms_list = []
    window_sizes = []

    for path in video_paths:
        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            raise SystemExit(f"Error: could not open video: {path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        caps.append(cap)
        wait_ms_list.append(max(1, int(1000.0 / fps)))
        window_sizes.append((width, height))

    global_wait_ms = max(wait_ms_list) if wait_ms_list else 1

    motion_histories_list = []
    motion_label_histories_list = []
    bbox_histories_list = []
    prev_centers_list = []
    person_sequences_list = []
    prev_gray_list = []
    pipeline_stage_list = []
    robot_moving_list = []
    lying_detected_list = []
    stopped_at_frame_list = []
    motion_check_frames_list = []
    prev_camera_motion_list = []
    last_camera_motion_score_list = []
    last_camera_shift_x_list = []
    last_camera_shift_y_list = []
    last_camera_shift_magnitude_list = []
    last_gmc_status_list = []
    last_gmc_points_list = []
    next_track_id_list = []
    frame_number_list = []
    last_processed_result_version_list = []

    for _ in caps:
        motion_histories_list.append({})
        motion_label_histories_list.append({})
        bbox_histories_list.append({})
        prev_centers_list.append({})
        person_sequences_list.append({})
        prev_gray_list.append(None)
        prev_camera_motion_list.append("unknown")
        last_camera_motion_score_list.append(0.0)
        last_camera_shift_x_list.append(0.0)
        last_camera_shift_y_list.append(0.0)
        last_camera_shift_magnitude_list.append(0.0)
        last_gmc_status_list.append("not_started")
        last_gmc_points_list.append(0)
        next_track_id_list.append(0)
        frame_number_list.append(0)
        last_processed_result_version_list.append(None)
        pipeline_stage_list.append(pipeline_stage)
        robot_moving_list.append(ROBOT_MOVING)
        lying_detected_list.append(LYING_DETECTED)
        stopped_at_frame_list.append(STOPPED_AT_FRAME)
        motion_check_frames_list.append(MOTION_CHECK_FRAMES)

    for idx, (width, height) in enumerate(window_sizes):
        title = f"Pose Stream {idx + 1}"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, width, height)

        row = idx // TILE_COLS
        col = idx % TILE_COLS

        x = col * (width + WINDOW_PAD)
        y = row * (height + WINDOW_PAD)

        cv2.moveWindow(title, x, y)

    latest_frames = {}
    latest_frame_time = {}
    last_results = {}
    last_result_time = {}
    last_result_version = {}
    last_latency_ms = {}
    last_inference_time_ms = {}
    latency_sum = {}
    latency_count = {}

    lock = threading.Lock()
    stop_event = threading.Event()

    worker = None

    if mode == "batch":

        def inference_loop():
            while not stop_event.is_set():
                with lock:
                    batch_frames = []
                    batch_indices = []

                    for idx, frame in latest_frames.items():
                        batch_frames.append(frame)
                        batch_indices.append(idx)

                if not batch_frames:
                    time.sleep(0.01)
                    continue

                inference_start = time.time()
                results = model(batch_frames, device=device, verbose=False)
                batch_inference_time_ms = (time.time() - inference_start) * 1000.0

                with lock:
                    now = time.time()

                    for result, idx in zip(results, batch_indices):
                        capture_time = latest_frame_time.get(idx)

                        if capture_time is not None:
                            latency_ms = (now - capture_time) * 1000.0
                            last_latency_ms[idx] = latency_ms
                            latency_sum[idx] = latency_sum.get(idx, 0.0) + latency_ms
                            latency_count[idx] = latency_count.get(idx, 0) + 1

                        last_inference_time_ms[idx] = batch_inference_time_ms

                        if result.boxes is None or result.keypoints is None:
                            last_results[idx] = (None, None, None, None)
                            last_result_time[idx] = now
                            last_result_version[idx] = last_result_version.get(idx, 0) + 1
                            continue

                        box_confs = None
                        if result.boxes.conf is not None:
                            box_confs = result.boxes.conf.cpu().numpy()

                        last_results[idx] = (
                            result.boxes.xyxy.cpu().numpy(),
                            box_confs,
                            result.keypoints.xy.cpu().numpy(),
                            result.keypoints.conf.cpu().numpy(),
                        )

                        last_result_time[idx] = now
                        last_result_version[idx] = last_result_version.get(idx, 0) + 1

        worker = threading.Thread(target=inference_loop, daemon=True)
        worker.start()

    fps_last_time = time.time()
    fps_frames_shown = 0

    performance_file, prediction_file, performance_writer, prediction_writer = init_logs()

    print(f"Writing performance log to: {PERFORMANCE_LOG}")
    print(f"Writing prediction log to: {PREDICTION_LOG}")

    try:
        while True:
            any_open = False

            for idx, cap in enumerate(caps):
                if not cap.isOpened():
                    continue

                frame_start_time = time.time()

                decode_start = time.time()
                capture_time = time.time()
                ret, frame = cap.read()
                decode_time_ms = (time.time() - decode_start) * 1000.0

                if not ret:
                    cap.release()
                    continue

                any_open = True

                frame_number_list[idx] += 1
                frame_number = frame_number_list[idx]
                video_name = os.path.basename(video_paths[idx])

                gmc_start = time.time()
                run_gmc_now = (
                    prev_gray_list[idx] is None
                    or not GLOBAL_MOTION_COMPENSATION
                    or frame_number % GMC_EVERY_N_FRAMES == 0
                )

                if run_gmc_now:
                    (
                        camera_motion,
                        new_gray,
                        camera_motion_score,
                        camera_shift_x,
                        camera_shift_y,
                        camera_shift_magnitude,
                        gmc_status,
                        gmc_points,
                    ) = estimate_global_motion(
                        prev_gray_list[idx],
                        frame,
                        prev_camera_motion_list[idx],
                    )

                    last_camera_motion_score_list[idx] = camera_motion_score
                    last_camera_shift_x_list[idx] = camera_shift_x
                    last_camera_shift_y_list[idx] = camera_shift_y
                    last_camera_shift_magnitude_list[idx] = camera_shift_magnitude
                    last_gmc_status_list[idx] = gmc_status
                    last_gmc_points_list[idx] = gmc_points
                else:
                    # Fast path: do not run optical flow on this frame.
                    # We still update the grayscale frame so the next GMC run compares
                    # against the latest frame, not a frame from many steps ago.
                    new_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    camera_motion = prev_camera_motion_list[idx]
                    camera_motion_score = last_camera_motion_score_list[idx]
                    camera_shift_x = last_camera_shift_x_list[idx] if GMC_REUSE_LAST_SHIFT else 0.0
                    camera_shift_y = last_camera_shift_y_list[idx] if GMC_REUSE_LAST_SHIFT else 0.0
                    camera_shift_magnitude = last_camera_shift_magnitude_list[idx] if GMC_REUSE_LAST_SHIFT else 0.0
                    gmc_status = f"reused_last_shift_skip_{GMC_EVERY_N_FRAMES}_frames"
                    gmc_points = last_gmc_points_list[idx]

                prev_gray_list[idx] = new_gray
                prev_camera_motion_list[idx] = camera_motion
                gmc_time_ms = (time.time() - gmc_start) * 1000.0

                if mode == "batch":
                    with lock:
                        latest_frames[idx] = frame
                        latest_frame_time[idx] = capture_time

                        boxes, box_confs, kpts_xy, kpts_conf = last_results.get(
                            idx,
                            (None, None, None, None),
                        )

                        result_time = last_result_time.get(idx)
                        inference_time_ms = last_inference_time_ms.get(idx, "")
                        result_version = last_result_version.get(idx, 0)

                    is_new_result = result_version != last_processed_result_version_list[idx]
                    last_processed_result_version_list[idx] = result_version

                else:
                    inference_start = time.time()
                    results = model(frame, device=device, verbose=False)
                    inference_time_ms = (time.time() - inference_start) * 1000.0

                    result = results[0]

                    if result.boxes is not None and result.keypoints is not None:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        box_confs = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else None
                        kpts_xy = result.keypoints.xy.cpu().numpy()
                        kpts_conf = result.keypoints.conf.cpu().numpy()
                    else:
                        boxes, box_confs, kpts_xy, kpts_conf = None, None, None, None

                    result_time = None
                    is_new_result = True

                    latency_ms = (time.time() - capture_time) * 1000.0
                    last_latency_ms[idx] = latency_ms
                    latency_sum[idx] = latency_sum.get(idx, 0.0) + latency_ms
                    latency_count[idx] = latency_count.get(idx, 0) + 1

                motion_histories = motion_histories_list[idx]
                motion_label_histories = motion_label_histories_list[idx]
                bbox_histories = bbox_histories_list[idx]
                prev_centers = prev_centers_list[idx]
                person_sequences = person_sequences_list[idx]
                pipeline_stage = pipeline_stage_list[idx]
                robot_moving = robot_moving_list[idx]
                lying_detected = lying_detected_list[idx]
                stopped_at_frame = stopped_at_frame_list[idx]
                motion_check_frames = motion_check_frames_list[idx]
                next_track_id = next_track_id_list[idx]

                postprocess_start = time.time()

                new_prev_centers, next_track_id, prediction_rows = draw_detections(
                    frame,
                    boxes,
                    box_confs,
                    kpts_xy,
                    kpts_conf,
                    motion_histories,
                    motion_label_histories,
                    bbox_histories,
                    prev_centers,
                    next_track_id,
                    is_new_result,
                    person_sequences,
                    frame.shape,
                    idx,
                    frame_number,
                    stgcn_sequence_length,
                    stgcn_use_confidence,
                    stgcn_save_dir,
                    stgcn_model,
                    pipeline_stage,
                    robot_moving,
                    lying_detected,
                    stopped_at_frame,
                    motion_check_frames,
                )

                postprocess_time_ms = (time.time() - postprocess_start) * 1000.0

                prev_centers_list[idx] = new_prev_centers
                next_track_id_list[idx] = next_track_id
                pipeline_stage_list[idx] = pipeline_stage
                robot_moving_list[idx] = robot_moving
                lying_detected_list[idx] = lying_detected
                stopped_at_frame_list[idx] = stopped_at_frame

                timestamp = now_timestamp()

                for row in prediction_rows:
                    confidence = row["confidence"]

                    if isinstance(confidence, float):
                        confidence = f"{confidence:.4f}"

                    prediction_writer.writerow([
                        timestamp,
                        idx + 1,
                        video_name,
                        frame_number,
                        row["person_id"],
                        f"{row['bbox_x1']:.2f}",
                        f"{row['bbox_y1']:.2f}",
                        f"{row['bbox_x2']:.2f}",
                        f"{row['bbox_y2']:.2f}",
                        confidence,
                        f"{row['bbox_height_px']:.2f}",
                        f"{row['bbox_height_ratio']:.4f}",
                        row["distance_category"],
                        row["keypoints_detected"],
                        row["person_motion"],
                        f"{row['raw_person_motion_px']:.2f}",
                        f"{row['corrected_person_motion_px']:.2f}",
                        f"{row['person_motion_px']:.2f}",
                        f"{row['person_motion_ratio']:.4f}",
                        row["stgcn_sequence_ready"],
                        str(row["stgcn_tensor_shape"]),
                        row["stgcn_saved_path"] or "",
                        row["stgcn_action_class"],
                        row["faint_class"],
                    ])

                total_frame_time_ms = (time.time() - frame_start_time) * 1000.0
                fps = 1000.0 / total_frame_time_ms if total_frame_time_ms > 0 else 0.0
                people_detected = len(prediction_rows)
                latency_ms = last_latency_ms.get(idx, "")

                performance_writer.writerow([
                    timestamp,
                    idx + 1,
                    video_name,
                    frame_number,
                    f"{decode_time_ms:.2f}",
                    f"{gmc_time_ms:.2f}",
                    f"{inference_time_ms:.2f}" if isinstance(inference_time_ms, float) else inference_time_ms,
                    f"{postprocess_time_ms:.2f}",
                    f"{total_frame_time_ms:.2f}",
                    f"{fps:.2f}",
                    people_detected,
                    f"{latency_ms:.2f}" if isinstance(latency_ms, float) else latency_ms,
                    mode,
                ])

                performance_file.flush()
                prediction_file.flush()

                cv2.putText(
                    frame,
                    f"camera: {camera_motion} shift={camera_shift_magnitude:.1f}px gmc={gmc_time_ms:.1f}ms",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                )

                if idx in last_latency_ms:
                    cv2.putText(
                        frame,
                        f"latency: {int(last_latency_ms[idx])} ms",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )

                cv2.imshow(f"Pose Stream {idx + 1}", frame)
                fps_frames_shown += 1

            if not any_open:
                break

            now = time.time()

            if now - fps_last_time >= 1.0:
                total_fps = fps_frames_shown / (now - fps_last_time)

                latency_parts = []

                for idx in sorted(latency_count.keys()):
                    count = latency_count.get(idx, 0)

                    if count:
                        avg_ms = latency_sum.get(idx, 0.0) / count
                        latency_parts.append(f"s{idx + 1}={avg_ms:.0f}ms")

                    latency_sum[idx] = 0.0
                    latency_count[idx] = 0

                latency_text = ", ".join(latency_parts)

                if latency_text:
                    print(f"Total FPS (display): {total_fps:.1f} | avg latency: {latency_text}")
                else:
                    print(f"Total FPS (display): {total_fps:.1f}")

                fps_frames_shown = 0
                fps_last_time = now

            key = cv2.waitKey(global_wait_ms) & 0xFF

            if key == ord("q"):
                break

    finally:
        stop_event.set()

        if worker is not None:
            worker.join(timeout=1.0)

        for cap in caps:
            if cap.isOpened():
                cap.release()

        performance_file.close()
        prediction_file.close()

        cv2.destroyAllWindows()

        print(f"Saved performance log: {PERFORMANCE_LOG}")
        print(f"Saved prediction log: {PREDICTION_LOG}")


if __name__ == "__main__":
    main()