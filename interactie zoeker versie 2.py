import json
import numpy as np
import os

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
    return np.load(activity_path).astype(np.float32)

# === 2. ACTIVITEIT IN BBOX BEREKENEN ===
def compute_activity_in_bbox(activity_frame_index, bbox, activity_map):
    if activity_frame_index < 0 or activity_frame_index >= activity_map.shape[0]:
        return np.nan

    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = np.clip([x1, x2], 0, activity_map.shape[2]-1)
    y1, y2 = np.clip([y1, y2], 0, activity_map.shape[1]-1)

    region = activity_map[activity_frame_index, y1:y2, x1:x2]
    mask = region > 2.0
    total = np.sum(region[mask], dtype=np.float32)

    if np.isinf(total) or np.isnan(total):
        return 0

    return int(total)

# === 3. INTERACTIEVE MOMENTEN ZOEKEN ===
def find_interactions(pig_data, activity_map, activity_path, max_minutes=2, dist_thresh=200, act_thresh=30000):
    basename = os.path.basename(activity_path).split("_full.npy")[0]
    results = []

    for sec in range(min(max_minutes * 60, activity_map.shape[0])):
        pigs = pig_data.get(sec, [])
        for i in range(len(pigs)):
            for j in range(i+1, len(pigs)):
                id1, center1, bbox1 = pigs[i]["AnimalID"], pigs[i]["Center"], pigs[i]["BBOX"]
                id2, center2, bbox2 = pigs[j]["AnimalID"], pigs[j]["Center"], pigs[j]["BBOX"]

                dist = int(np.linalg.norm(np.array(center1) - np.array(center2)))

                if dist < dist_thresh:
                    act1 = compute_activity_in_bbox(sec, bbox1, activity_map)
                    act2 = compute_activity_in_bbox(sec, bbox2, activity_map)

                    if act1 > act_thresh and act2 > act_thresh:
                        minute = sec // 60
                        second = sec % 60
                        moment = f"{basename}_{minute:02d}_{second:02d}"
                        results.append({
                            "moment": moment,
                            "basename": basename,
                            "time": (minute, second),
                            "sec": sec,
                            "IDs": (id1, id2),
                            "afstand": dist,
                            "activiteit": (act1, act2)
                        })
    return results

# === 4. PADEN EN RUN ===
json_path  = r"F:\\SecurePig\\bboxes\\2_2024_06_17_10_0000_3.json"
activity_path = r"F:\\SecurePig\\fullMaps\\D68VOGH23.20240617_100000_full.npy"

pig_data = load_pig_data(json_path)
activity_map = load_activity_map(activity_path)

resultaten = find_interactions(pig_data, activity_map, activity_path,
                               max_minutes=20, dist_thresh=120, act_thresh=100000)

# === 5. MOOI OVERZICHT IN TERMINAL ===
print("\nGevonden interacties:")
print("=" * 80)
for r in resultaten:
    tijd = f"{r['time'][0]:02d}:{r['time'][1]:02d}"
    print(f"{r['moment']}  |  Tijd: {tijd}  |  Varkens: {r['IDs'][0]} & {r['IDs'][1]}  |  Afstand: {r['afstand']} px  |  Activiteit: {r['activiteit']}")
print("=" * 80)
