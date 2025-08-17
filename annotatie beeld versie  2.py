# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 15:52:27 2025

@author: chiel
"""

import json
import cv2
import numpy as np

# === 1. DATA LADEN ===
def load_pig_data(json_path):
    with open(json_path, 'r') as f:
        raw = json.load(f)
    data = {}
    for sec_str, pigs in raw.items():
        sec = int(sec_str)
        data[sec] = [
            {"AnimalID": p["AnimalID"], "BBOX": p["BBOX"], "Center": p["Center"]}
            for p in pigs.values()
            if p.get("AnimalID") is not None and p.get("BBOX") and p.get("Center")
        ]
    return data

def load_activity_map(activity_path):
    return np.load(activity_path)

# === 2. ACTIVITEIT IN BBOX BEREKENEN ===
def compute_activity_in_bbox(activity_frame_index, bbox, activity_map):
    if activity_frame_index < 0 or activity_frame_index >= activity_map.shape[0]:
        return np.nan

    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = np.clip([x1, x2], 0, activity_map.shape[2]-1)
    y1, y2 = np.clip([y1, y2], 0, activity_map.shape[1]-1)

    region = activity_map[activity_frame_index, y1:y2, x1:x2]
    total = np.sum(region, dtype=np.float32)

    if np.isinf(total) or np.isnan(total):
        print(f"[WAARSCHUWING] Ongeldige activiteit in activiteitsframe {activity_frame_index}, BBOX {bbox}")
        return 0

    return int(total)

# === 3. VIDEO MET ANNOTATIES EN ACTIVITEIT AFSPELEN ===
def play_video_with_annotations(video_path, pig_data, activity_map, lead_seconds):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_seconds = total_frames // fps

    current_frame = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 360))

        second = current_frame // fps
        ann_sec = second + lead_seconds
        act_sec = second + lead_seconds  # activiteitsindex komt overeen met ann_sec

        if ann_sec in pig_data:
            for pig in pig_data[ann_sec]:
                x1, y1, x2, y2 = [int(v) for v in pig["BBOX"]]
                cx, cy = [int(c) for c in pig["Center"]]
                animal_id = pig["AnimalID"]

                # Teken BBOX en ID
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                cv2.putText(frame, str(animal_id), (cx, cy - 10),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=0.7, color=(0, 255, 0), thickness=2)

                # Bereken en toon activiteit
                activity_value = compute_activity_in_bbox(act_sec, pig["BBOX"], activity_map)
                cv2.putText(frame, str(activity_value), (cx, cy - 30),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=0.8, color=(0, 255, 0), thickness=2)

        cv2.imshow("Video met annotaties en activiteit", frame)

        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
            break

        current_frame += 1

    cap.release()
    cv2.destroyAllWindows()

# === 4. PADEN EN PARAMS ===
json_path  = r"F:\SecurePig\bboxes\2_2024_06_17_10_0000_3.json"
video_path = r"F:\SecurePig\videos\Experiment 3\D68VOGH23.20240617_100000.mp4"
activity_path = r"F:\SecurePig\fullMaps\D68VOGH23.20240617_100000_full.npy"     
lead_seconds  = -4
# === 5. RUN ===
pig_data = load_pig_data(json_path)
activity_map = load_activity_map(activity_path)
play_video_with_annotations(video_path, pig_data, activity_map, lead_seconds)
