import csv
import os
import threading
import time
from collections import Counter, deque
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
CAMERA_MOTION_THRESH = 15

# =========================
# Global motion compensation settings
# =========================
# Medium-capability camera motion compensation:
# - Tracks background feature points between frames.
# - Estimates how far the camera view shifted in x/y pixels.
# - Subtracts that camera shift from each person's bbox-centre movement.
#
# This is useful for small camera shake / slight camera movement.
# It is not perfect for fast pans, zooming, heavy blur, or major rotation.
GLOBAL_MOTION_COMPENSATION = True
GMC_MAX_CORNERS = 300
GMC_QUALITY_LEVEL = 0.01
GMC_MIN_DISTANCE = 7
GMC_MIN_TRACKED_POINTS = 20
GMC_RANSAC_REPROJ_THRESH = 3.0
GMC_EDGE_MASK_RATIO = 0.12
GMC_IGNORE_LARGE_SHIFT_PX = 120.0

# Performance controls for GMC.
# Optical flow is useful, but expensive. These settings make it lighter:
# - Downscale frames before optical flow.
# - Run full GMC only every N frames.
# - Reuse the last estimated camera shift on skipped frames.
GMC_EVERY_N_FRAMES = 5
GMC_PROCESS_WIDTH = 480
GMC_REUSE_LAST_SHIFT = True

# Hysteresis for camera motion based on estimated global shift magnitude.
# To become moving, shift must pass the higher enter threshold.
# To stop being moving, shift must drop below the lower exit threshold.
CAMERA_SHIFT_ENTER_PX = 3.0
CAMERA_SHIFT_EXIT_PX = 1.5

PERFORMANCE_LOG = "performance_log.csv"
PREDICTION_LOG = "prediction_log.csv"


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
        "posture",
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
        "scene_category",
    ])

    return performance_file, prediction_file, performance_writer, prediction_writer


def count_keypoints_detected(kpts_conf, conf_thresh=CONF_THRESH):
    if kpts_conf is None:
        return 0
    return int(sum(1 for conf in kpts_conf if conf > conf_thresh))


def classify_pose(kpts_xy, kpts_conf, box_xyxy=None, conf_thresh=CONF_THRESH):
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

    box_w = None
    box_h = None
    if box_xyxy is not None:
        x1, y1, x2, y2 = box_xyxy
        box_w = max(x2 - x1, 1.0)
        box_h = max(y2 - y1, 1.0)

    box_is_wide = box_w is not None and (box_w / box_h) > 1.2

    torso_flat = abs(shoulder_y - hip_y) / torso_len < 0.3
    hips_knees_flat = abs(hip_y - knee_y) / torso_len < 0.3

    if box_is_wide or ((torso_flat or hips_knees_flat) and body_width > body_height * 0.9):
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


def build_edge_mask(gray):
    """
    Build a mask that prefers the frame edges for camera-motion features.

    Why edges?
    People are often near the centre. The edges are more likely to contain
    background, so using edge features reduces the chance that moving people
    are mistaken as camera movement.
    """
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    strip = max(8, int(min(h, w) * GMC_EDGE_MASK_RATIO))

    mask[:strip, :] = 255
    mask[h - strip:, :] = 255
    mask[:, :strip] = 255
    mask[:, w - strip:] = 255

    return mask


def classify_camera_motion_from_shift(shift_magnitude, previous_camera_motion="unknown"):
    """
    Classify camera movement using hysteresis.

    This avoids flickering between static/moving when the estimated camera
    shift is near the threshold.
    """
    if previous_camera_motion == "moving":
        if shift_magnitude >= CAMERA_SHIFT_EXIT_PX:
            return "moving"
        return "static"

    if shift_magnitude >= CAMERA_SHIFT_ENTER_PX:
        return "moving"

    return "static"


def resize_gray_for_gmc(gray):
    """
    Resize grayscale frame for faster global motion compensation.

    Optical flow does not need the full-resolution frame. We estimate camera
    shift on a smaller image, then scale the dx/dy shift back to the original
    frame size.
    """
    h, w = gray.shape[:2]

    if GMC_PROCESS_WIDTH <= 0 or w <= GMC_PROCESS_WIDTH:
        return gray, 1.0, 1.0

    scale = GMC_PROCESS_WIDTH / float(w)
    new_w = int(w * scale)
    new_h = max(1, int(h * scale))

    small = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    scale_x = float(w) / float(new_w)
    scale_y = float(h) / float(new_h)

    return small, scale_x, scale_y


def estimate_global_motion(prev_gray, frame, previous_camera_motion="unknown"):
    """
    Estimate global camera shift between previous frame and current frame.

    Optimised version:
    - Converts the current frame to grayscale at full size for normal storage.
    - Downscales previous/current grayscale frames for optical flow.
    - Estimates camera shift on the smaller frame.
    - Scales the shift back to original-frame pixels.

    Returns:
    - camera_motion: static / moving / unknown
    - current gray frame at original size
    - camera_motion_score: same as shift magnitude for this version
    - camera_shift_x: estimated camera x-shift in original-frame pixels
    - camera_shift_y: estimated camera y-shift in original-frame pixels
    - camera_shift_magnitude: sqrt(dx^2 + dy^2)
    - gmc_status: explanation/debug status
    - gmc_points: number of tracked feature points used
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if prev_gray is None:
        return "unknown", gray, 0.0, 0.0, 0.0, 0.0, "no_previous_frame", 0

    if not GLOBAL_MOTION_COMPENSATION:
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = float(diff.mean())
        camera_motion = "moving" if motion_score > CAMERA_MOTION_THRESH else "static"
        return camera_motion, gray, motion_score, 0.0, 0.0, 0.0, "disabled_absdiff", 0

    prev_small, scale_x, scale_y = resize_gray_for_gmc(prev_gray)
    gray_small, _, _ = resize_gray_for_gmc(gray)

    edge_mask = build_edge_mask(prev_small)

    prev_pts = cv2.goodFeaturesToTrack(
        prev_small,
        maxCorners=GMC_MAX_CORNERS,
        qualityLevel=GMC_QUALITY_LEVEL,
        minDistance=GMC_MIN_DISTANCE,
        mask=edge_mask,
    )

    # Fallback: if edges do not have enough texture, use the whole frame.
    if prev_pts is None or len(prev_pts) < GMC_MIN_TRACKED_POINTS:
        prev_pts = cv2.goodFeaturesToTrack(
            prev_small,
            maxCorners=GMC_MAX_CORNERS,
            qualityLevel=GMC_QUALITY_LEVEL,
            minDistance=GMC_MIN_DISTANCE,
            mask=None,
        )

    if prev_pts is None or len(prev_pts) < GMC_MIN_TRACKED_POINTS:
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = float(diff.mean())
        camera_motion = "moving" if motion_score > CAMERA_MOTION_THRESH else "static"
        return camera_motion, gray, motion_score, 0.0, 0.0, 0.0, "not_enough_features_absdiff", 0

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_small,
        gray_small,
        prev_pts,
        None,
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    if curr_pts is None or status is None:
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = float(diff.mean())
        camera_motion = "moving" if motion_score > CAMERA_MOTION_THRESH else "static"
        return camera_motion, gray, motion_score, 0.0, 0.0, 0.0, "optical_flow_failed_absdiff", 0

    valid = status.reshape(-1) == 1
    prev_valid = prev_pts.reshape(-1, 2)[valid]
    curr_valid = curr_pts.reshape(-1, 2)[valid]
    gmc_points = int(len(prev_valid))

    if gmc_points < GMC_MIN_TRACKED_POINTS:
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = float(diff.mean())
        camera_motion = "moving" if motion_score > CAMERA_MOTION_THRESH else "static"
        return camera_motion, gray, motion_score, 0.0, 0.0, 0.0, "not_enough_tracked_points_absdiff", gmc_points

    transform, inliers = cv2.estimateAffinePartial2D(
        prev_valid,
        curr_valid,
        method=cv2.RANSAC,
        ransacReprojThreshold=GMC_RANSAC_REPROJ_THRESH,
    )

    gmc_status = f"affine_ransac_downscaled_{GMC_PROCESS_WIDTH}px"

    if transform is not None:
        small_shift_x = float(transform[0, 2])
        small_shift_y = float(transform[1, 2])
    else:
        # Fallback: use median feature displacement.
        flows = curr_valid - prev_valid
        small_shift_x = float(np.median(flows[:, 0]))
        small_shift_y = float(np.median(flows[:, 1]))
        gmc_status = f"median_flow_fallback_downscaled_{GMC_PROCESS_WIDTH}px"

    camera_shift_x = small_shift_x * scale_x
    camera_shift_y = small_shift_y * scale_y
    camera_shift_magnitude = magnitude_from_dxdy(camera_shift_x, camera_shift_y) or 0.0

    # Safety fallback: very large estimated shifts are often bad optical flow.
    if camera_shift_magnitude > GMC_IGNORE_LARGE_SHIFT_PX:
        camera_shift_x = 0.0
        camera_shift_y = 0.0
        camera_shift_magnitude = 0.0
        diff = cv2.absdiff(prev_gray, gray)
        motion_score = float(diff.mean())
        camera_motion = "moving" if motion_score > CAMERA_MOTION_THRESH else "static"
        return camera_motion, gray, motion_score, camera_shift_x, camera_shift_y, camera_shift_magnitude, "rejected_large_shift_absdiff", gmc_points

    camera_motion = classify_camera_motion_from_shift(
        camera_shift_magnitude,
        previous_camera_motion,
    )

    return (
        camera_motion,
        gray,
        camera_shift_magnitude,
        camera_shift_x,
        camera_shift_y,
        camera_shift_magnitude,
        gmc_status,
        gmc_points,
    )


# =========================
# Camera/person motion functions
# =========================

def detect_camera_motion(prev_gray, frame):
    """
    Detect whether the camera is static or moving by comparing
    the current frame with the previous frame.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if prev_gray is None:
        return "unknown", gray, 0.0

    diff = cv2.absdiff(prev_gray, gray)
    motion_score = float(diff.mean())

    if motion_score > CAMERA_MOTION_THRESH:
        return "moving", gray, motion_score

    return "static", gray, motion_score


def calculate_person_motion(prev_center, current_center):
    """
    Calculate raw pixel movement between previous and current bbox centre.
    """
    dx, dy = calculate_center_displacement(prev_center, current_center)
    return magnitude_from_dxdy(dx, dy)


def calculate_compensated_person_motion(prev_center, current_center, camera_shift_x, camera_shift_y):
    """
    Calculate person movement after subtracting estimated camera shift.

    Raw movement includes both person movement and camera movement.
    Corrected movement tries to remove camera movement:

        corrected_dx = raw_dx - camera_shift_x
        corrected_dy = raw_dy - camera_shift_y
    """
    raw_dx, raw_dy = calculate_center_displacement(prev_center, current_center)

    if raw_dx is None or raw_dy is None:
        return None, None

    raw_motion_px = magnitude_from_dxdy(raw_dx, raw_dy)
    corrected_dx = raw_dx - camera_shift_x
    corrected_dy = raw_dy - camera_shift_y
    corrected_motion_px = magnitude_from_dxdy(corrected_dx, corrected_dy)

    return raw_motion_px, corrected_motion_px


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


def classify_scene_category(camera_motion, person_motion, posture):
    """
    Combine camera motion, person motion, and posture into final scene category.
    """

    if posture == "lying" and person_motion == "motionless":
        return "lying_motionless_person"

    if posture == "standing" and person_motion == "motionless":
        return "standing_motionless_person"

    if camera_motion == "static" and person_motion in ["motionless", "slight_motion"]:
        return "static_camera_static_person"

    if camera_motion == "static" and person_motion == "moving":
        return "static_camera_moving_person"

    if camera_motion == "moving" and person_motion in ["motionless", "slight_motion"]:
        return "moving_camera_compensated_static_person"

    if camera_motion == "moving" and person_motion == "moving":
        return "moving_camera_compensated_moving_person"

    return "unknown"


def draw_detections(
    frame,
    boxes,
    box_confs,
    kpts_xy,
    kpts_conf,
    track_histories,
    motion_histories,
    motion_label_histories,
    bbox_histories,
    prev_centers,
    next_track_id,
    camera_motion,
    camera_motion_score,
    camera_shift_x,
    camera_shift_y,
    camera_shift_magnitude,
    gmc_status,
    gmc_points,
    is_new_result,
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
            track_histories[next_track_id] = deque(maxlen=SMOOTH_WINDOW)
            motion_histories[next_track_id] = deque(maxlen=MOTION_WINDOW)
            motion_label_histories[next_track_id] = "unknown"
            bbox_histories[next_track_id] = deque(maxlen=BBOX_SMOOTH_WINDOW)
            next_track_id += 1

    new_prev_centers = {}

    for i in range(detection_count):
        raw_x1, raw_y1, raw_x2, raw_y2 = boxes[i]

        raw_label = classify_pose(kpts_xy[i], kpts_conf[i], boxes[i])
        label = raw_label

        track_id = assigned_ids.get(i)
        current_center = current_centers[i]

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
            # Smooth posture label
            track_histories[track_id].append(raw_label)
            label = majority_label(track_histories[track_id])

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
                raw_motion, corrected_motion = calculate_compensated_person_motion(
                    prev_center,
                    current_center,
                    camera_shift_x,
                    camera_shift_y,
                )

                if raw_motion is not None and corrected_motion is not None:
                    # Ignore extremely tiny bbox jitter after compensation.
                    if raw_motion < MIN_MOTION_PX:
                        raw_motion = 0.0

                    if corrected_motion < MIN_MOTION_PX:
                        corrected_motion = 0.0

                    raw_person_motion_px = raw_motion
                    corrected_person_motion_px = corrected_motion

                    # Use corrected motion for the actual movement label.
                    person_motion_px = corrected_person_motion_px
                    person_motion_ratio = calculate_motion_ratio(person_motion_px, boxes[i])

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

        scene_category = classify_scene_category(camera_motion, person_motion, label)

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
            "posture": label,
            "keypoints_detected": count_keypoints_detected(kpts_conf[i]),
            "camera_motion": camera_motion,
            "camera_motion_score": camera_motion_score,
            "camera_shift_x": camera_shift_x,
            "camera_shift_y": camera_shift_y,
            "camera_shift_magnitude": camera_shift_magnitude,
            "gmc_status": gmc_status,
            "gmc_points": gmc_points,
            "person_motion": person_motion,
            "raw_person_motion_px": avg_raw_person_motion_px,
            "corrected_person_motion_px": avg_corrected_person_motion_px,
            "person_motion_px": avg_person_motion_px,
            "person_motion_ratio": avg_person_motion_ratio,
            "scene_category": scene_category,
        })

        display_label = f"{label} | {person_motion} | {distance_category} | {scene_category}"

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
    print(f"Loading pose model: {model_path}")

    model = YOLO(model_path)
    model.to(device)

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

    track_histories_list = []
    motion_histories_list = []
    motion_label_histories_list = []
    bbox_histories_list = []
    prev_centers_list = []
    prev_gray_list = []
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
        track_histories_list.append({})
        motion_histories_list.append({})
        motion_label_histories_list.append({})
        bbox_histories_list.append({})
        prev_centers_list.append({})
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

                track_histories = track_histories_list[idx]
                motion_histories = motion_histories_list[idx]
                motion_label_histories = motion_label_histories_list[idx]
                bbox_histories = bbox_histories_list[idx]
                prev_centers = prev_centers_list[idx]
                next_track_id = next_track_id_list[idx]

                postprocess_start = time.time()

                new_prev_centers, next_track_id, prediction_rows = draw_detections(
                    frame,
                    boxes,
                    box_confs,
                    kpts_xy,
                    kpts_conf,
                    track_histories,
                    motion_histories,
                    motion_label_histories,
                    bbox_histories,
                    prev_centers,
                    next_track_id,
                    camera_motion,
                    camera_motion_score,
                    camera_shift_x,
                    camera_shift_y,
                    camera_shift_magnitude,
                    gmc_status,
                    gmc_points,
                    is_new_result,
                )

                postprocess_time_ms = (time.time() - postprocess_start) * 1000.0

                prev_centers_list[idx] = new_prev_centers
                next_track_id_list[idx] = next_track_id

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
                        row["posture"],
                        row["keypoints_detected"],
                        row["camera_motion"],
                        f"{row['camera_motion_score']:.2f}",
                        f"{row['camera_shift_x']:.2f}",
                        f"{row['camera_shift_y']:.2f}",
                        f"{row['camera_shift_magnitude']:.2f}",
                        row["gmc_status"],
                        row["gmc_points"],
                        row["person_motion"],
                        f"{row['raw_person_motion_px']:.2f}",
                        f"{row['corrected_person_motion_px']:.2f}",
                        f"{row['person_motion_px']:.2f}",
                        f"{row['person_motion_ratio']:.4f}",
                        row["scene_category"],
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