# -*- coding: utf-8 -*-
"""
Created on Tue Jul  8 16:18:31 2025

@author: chiel
"""

import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import morphology, measure
from sklearn.cluster import KMeans

# -------- JSON inlezen --------
def load_pig_data(path):
    with open(path, 'r') as f:
        json_data = json.load(f)

    data_per_second = {}
    for sec_str, pigs in json_data.items():
        sec = int(sec_str)
        data_per_second[sec] = [
            { "AnimalID": p["AnimalID"],
              "BBOX": p["BBOX"],
              "Center": p["Center"] }
            for p in pigs.values()
            if p["AnimalID"] is not None and p["BBOX"] and p["Center"]
        ]
    return data_per_second

# -------- Optical flow activiteitsmasker en detectie --------
def pig_mask(frame):
    frame = frame.astype(np.float32)
    smaller_frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)

    high = smaller_frame > 4
    high_m = morphology.binary_closing(high, selem=morphology.disk(38))
    high_m = morphology.remove_small_objects(high_m, 100)

    medium = smaller_frame > 1.5
    medium_m = morphology.binary_closing(medium, selem=morphology.disk(50))
    medium_m = morphology.remove_small_objects(medium_m, 625)

    mask = high_m | medium_m
    return mask, smaller_frame

def get_pig_coordinates(mask, smaller_frame, single_pig_area):
    labeled = measure.label(mask)
    coordinates = []

    for i in range(1, labeled.max() + 1):
        if np.sum(labeled == i) < single_pig_area:
            centroid = measure.centroid(labeled == i)
            coordinates.append([centroid[1], centroid[0]])
        else:
            refined_mask = (labeled == i) & (smaller_frame > 0.5)
            n_estimated = max(1, np.sum(refined_mask) // single_pig_area)
            X = np.stack(np.nonzero(refined_mask), axis=1).astype(float)

            if len(X) >= n_estimated:
                kmeans = KMeans(n_clusters=n_estimated, random_state=0)
                kmeans.fit(X)
                for center in kmeans.cluster_centers_:
                    coordinates.append([center[1], center[0]])

    return coordinates

# -------- Parameters en paden --------
json_path = r"F:\SecurePig\bboxes\2_2024_06_17_10_0000_3.json"
video_path = r"F:\SecurePig\videos\Experiment 3\D68VOGH23.20240617_100000.mp4"
activity_path = r"F:\SecurePig\fullMaps\D68VOGH23.20240617_100000_full.npy"
lead_seconds = -4
frame_idx = 7  # seconde 7
single_pig_area = 6250

# -------- Stap 1: Laad data --------
pig_data = load_pig_data(json_path)
cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_MSEC, frame_idx * 1000)
ret, frame = cap.read()
cap.release()

activity_map = np.load(activity_path)
activity_frame = activity_map[frame_idx].astype(np.float32)
mask, smaller_frame = pig_mask(activity_frame)
coordinates = get_pig_coordinates(mask, smaller_frame, single_pig_area)

# -------- Stap 2: Toon frame met BBOX, activiteit --------
ann_sec = frame_idx + lead_seconds
if ann_sec in pig_data:
    for pig in pig_data[ann_sec]:
        x1, y1, x2, y2 = [int(c * 2) for c in pig["BBOX"]]
        cx, cy = [int(c * 2) for c in pig["Center"]]
        animal_id = pig["AnimalID"]

        # BBOX en ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(frame, str(animal_id), (cx, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        

plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
plt.title("Video frame met BBOX & ID")
plt.axis('off')
plt.show()

# -------- Stap 3: Toon activity map apart --------
plt.figure(figsize=(8, 6))
plt.imshow(smaller_frame, cmap='hot')
plt.title("Activiteitsmap (optical flow)")
plt.axis('off')
plt.show()

# -------- Stap 4: Activiteitsmap met gedetecteerde varkens --------
plt.figure(figsize=(8, 6))
plt.imshow(smaller_frame, cmap='hot')

# Plot gedetecteerde varkens als groene bolletjes
for cx, cy in coordinates:
    plt.scatter(cx, cy, color='lime', s=80, edgecolors='black', linewidths=1.2)

plt.title("Activiteitsmap met gedetecteerde varkens")
plt.axis('off')
plt.show()
