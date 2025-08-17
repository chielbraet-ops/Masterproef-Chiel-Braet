# -*- coding: utf-8 -*-
"""
Created on Tue Jul  8 20:18:38 2025

@author: chiel
"""

import os
import json
import numpy as np
import csv
from collections import defaultdict
import re

def load_bbox_data(json_path):
    try:
        with open(json_path, 'r') as f:
            raw = json.load(f)
    except Exception as e:
        print(f"[FOUT] {json_path}: {e}")
        return {}

    data = {}
    for frame_str, pigs_dict in raw.items():
        frame = int(frame_str)
        pigs_in_frame = []
        for pig in pigs_dict.values():
            animal_id = pig.get("AnimalID")
            bbox = pig.get("BBOX")
            center = pig.get("Center")
            if animal_id is not None and bbox and center and len(bbox) == 4:
                pigs_in_frame.append({"AnimalID": animal_id, "BBOX": bbox, "Center": center})
        if pigs_in_frame:
            data[frame] = pigs_in_frame
    return data

def load_activity_map(npy_path):
    try:
        return np.load(npy_path).astype(np.float32)
    except Exception as e:
        print(f"[FOUT] {npy_path}: {e}")
        return None

def compute_activity_in_bbox(activity_map, frame_idx, bbox):
    try:
        if activity_map is None or frame_idx >= activity_map.shape[0]:
            return 0.0
        x1, y1, x2, y2 = map(int, bbox)
        x1, x2 = np.clip([x1, x2], 0, activity_map.shape[2] - 1)
        y1, y2 = np.clip([y1, y2], 0, activity_map.shape[1] - 1)
        region = activity_map[frame_idx, y1:y2, x1:x2]
        return float(np.sum(region[region > 0]))
    except Exception as e:
        print(f"[FOUT] activiteitberekening: {e}")
        return 0.0

def pigs_within_distance(pigs, threshold=200):
    selected = set()
    for i in range(len(pigs)):
        c1 = pigs[i]["Center"]
        for j in range(i+1, len(pigs)):
            c2 = pigs[j]["Center"]
            dx, dy = c1[0] - c2[0], c1[1] - c2[1]
            if dx*dx + dy*dy < threshold**2:
                selected.add(pigs[i]["AnimalID"])
                selected.add(pigs[j]["AnimalID"])
    return selected

def group_files_by_hour(fullmaps_dir, bbox_dir):
    activity_by_hour_cam = defaultdict(lambda: defaultdict(list))
    bbox_by_hour_cam = defaultdict(lambda: defaultdict(str))
    used_files = []

    for f in os.listdir(fullmaps_dir):
        if not f.endswith("_full.npy"): continue
        match = re.match(r"D68VOGH(\d{2})\.(\d{8})_(\d{6})_full.npy", f)
        if not match: continue
        cam, date, time = match.groups()
        hour = time[:2]
        full_path = os.path.join(fullmaps_dir, f)
        activity_by_hour_cam[hour][cam].append(full_path)
        used_files.append(full_path)

    for f in os.listdir(bbox_dir):
        if not f.endswith(".json"): continue
        match = re.match(r"3_(\d{4})_(\d{2})_(\d{2})_(\d{2})_\d{4}_(\d).json", f)
        if not match: continue
        y, m, d, hour, cam = match.groups()
        full_path = os.path.join(bbox_dir, f)
        bbox_by_hour_cam[hour][cam] = full_path
        used_files.append(full_path)

    return activity_by_hour_cam, bbox_by_hour_cam, used_files

def process_all(fullmaps_dir, bbox_dir, output_csv):
    activity_by_hour_cam, bbox_by_hour_cam, used_files = group_files_by_hour(fullmaps_dir, bbox_dir)
    all_ids = set()
    data = defaultdict(dict)
    hours = sorted(activity_by_hour_cam.keys())

    for hour in hours:
        print(f"\n[INFO] Verwerken van uur {hour}...")
        activity_totals = defaultdict(float)
        ids_seen_this_hour = set()

        for cam in ['1', '2', '3', '4']:
            cam_id = str(int(cam) + 30)
            bbox_file = bbox_by_hour_cam[hour].get(cam)
            if not bbox_file or not os.path.exists(bbox_file):
                print(f"  [ONT] Geen bbox voor cam {cam} uur {hour}")
                continue

            bbox_data = load_bbox_data(bbox_file)
            activity_files = activity_by_hour_cam[hour].get(cam_id, [])
            if not activity_files:
                print(f"  [ONT] Geen activiteitsbestand voor cam {cam_id} uur {hour}")
                continue

            maps = [load_activity_map(p) for p in activity_files]
            maps = [m for m in maps if m is not None]
            if not maps:
                print(f"  [WAARSCHUWING] Lege activiteitsdata cam {cam_id} uur {hour}")
                continue

            activity_map = np.concatenate(maps, axis=0)
            print(f"  [INFO] {len(maps)} activiteitsbestanden ingeladen voor cam {cam_id} uur {hour}")

            for frame_idx, pigs in bbox_data.items():
                if frame_idx >= activity_map.shape[0]: continue
                close_ids = pigs_within_distance(pigs)
                for pig in pigs:
                    aid = pig["AnimalID"]
                    if aid not in close_ids:
                        continue
                    bbox = pig["BBOX"]
                    all_ids.add(aid)
                    ids_seen_this_hour.add(aid)
                    val = compute_activity_in_bbox(activity_map, frame_idx, bbox)
                    if val > 0:
                        activity_totals[aid] += val

        for aid in all_ids:
            if aid in activity_totals:
                data[aid][hour] = round(activity_totals[aid], 2)
            elif aid in ids_seen_this_hour:
                data[aid][hour] = 'stil'
            else:
                data[aid][hour] = 'ont'

    print("\n[INFO] Schrijf CSV...")
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["AnimalID"] + hours)
        for aid in sorted(all_ids):
            row = [aid] + [data[aid].get(h, 'ont') for h in hours]
            writer.writerow(row)
    print(f"[INFO] CSV opgeslagen: {output_csv}")

    print("\n[INFO] Gebruikte bestanden:")
    for f in sorted(used_files):
        print(f)

# Uitvoeren
process_all(
    fullmaps_dir=r"F:\\SecurePig\\fullMaps",
    bbox_dir=r"F:\\SecurePig\\bboxes",
    output_csv=r"F:\\SecurePig\\output\\activity_experiment2_proximity.csv"
)
