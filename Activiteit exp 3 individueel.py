import os
import json
import numpy as np
import csv
from collections import defaultdict
from math import dist


# ========== 1. JSON inlezen inclusief center ==========
def load_bbox_data(json_path):
    try:
        with open(json_path, 'r') as f:
            raw = json.load(f)
    except FileNotFoundError:
        return {}

    data = {}
    for frame_str, pigs_dict in raw.items():
        frame = int(frame_str)
        pigs_in_frame = []
        for pig in pigs_dict.values():
            animal_id = pig.get("AnimalID")
            bbox = pig.get("BBOX")
            center = pig.get("Center")
            if animal_id is not None and bbox and center:
                pigs_in_frame.append({
                    "AnimalID": animal_id,
                    "BBOX": bbox,
                    "Center": center
                })
        if pigs_in_frame:
            data[frame] = pigs_in_frame
    return data


# ========== 2. Activiteitsmap laden ==========
def load_activity_map(npy_path):
    if not os.path.exists(npy_path):
        return None
    return np.load(npy_path).astype(np.float32)


# ========== 3. Bereken activiteit per BBOX ==========
def compute_activity_in_bbox(activity_frame_index, bbox, activity_map):
    if activity_map is None or activity_frame_index >= activity_map.shape[0]:
        return 0.0

    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = np.clip([x1, x2], 0, activity_map.shape[2] - 1)
    y1, y2 = np.clip([y1, y2], 0, activity_map.shape[1] - 1)

    region = activity_map[activity_frame_index, y1:y2, x1:x2]
    mask = region > 0.0
    total = np.sum(region[mask], dtype=np.float32)

    return float(total) if np.isfinite(total) else 0.0


# ========== 4. Bestandsnamen genereren ==========
def generate_file_paths(hour):
    hour_str = f"{hour:02d}"
    bbox_files = []
    activity_files = []
    for cam in range(1, 5):
        bbox_path = fr"F:\\SecurePig\\bboxes\\2_2024_06_17_{hour_str}_0000_{cam}.json"
        activity_path = fr"F:\\SecurePig\\fullMaps\\D68VOGH{cam+1}1.20240617_{hour_str}0000_full.npy"
        bbox_files.append(bbox_path)
        activity_files.append(activity_path)
    return bbox_files, activity_files


# ========== 5. Verwerk 1 uur ==========
def process_hour(hour, animal_activity_table):
    hour_str = f"{hour:02d}"
    bbox_files, activity_files = generate_file_paths(hour)

    activity_per_animal = defaultdict(float)

    for bbox_path, activity_path in zip(bbox_files, activity_files):
        pig_data = load_bbox_data(bbox_path)
        activity_map = load_activity_map(activity_path)

        for frame_idx, pigs in pig_data.items():
            # Stap 1: bepaal welke varkens dicht bij elkaar zijn
            close_animals = set()
            for i in range(len(pigs)):
                for j in range(i + 1, len(pigs)):
                    center_i = pigs[i]["Center"]
                    center_j = pigs[j]["Center"]
                    if dist(center_i, center_j) <= 200:
                        close_animals.add(pigs[i]["AnimalID"])
                        close_animals.add(pigs[j]["AnimalID"])

            # Stap 2: enkel activiteit berekenen van deze varkens
            for pig in pigs:
                aid = pig["AnimalID"]
                if aid in close_animals:
                    bbox = pig["BBOX"]
                    activity = compute_activity_in_bbox(frame_idx, bbox, activity_map)
                    activity_per_animal[aid] += activity

    for animal_id, total in activity_per_animal.items():
        animal_activity_table[animal_id][hour_str] = round(total, 2)


# ========== 6. CSV schrijven ==========
def write_csv(animal_activity_table, output_csv_path, hours):
    with open(output_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ["AnimalID"] + [f"{h:02d}" for h in hours]
        writer.writerow(header)

        for animal_id in sorted(animal_activity_table.keys()):
            row = [animal_id]
            for h in hours:
                val = animal_activity_table[animal_id].get(f"{h:02d}", 0.0)
                row.append(round(val, 2))
            writer.writerow(row)


# ========== 7. Hoofduitvoering ==========
if __name__ == "__main__":
    output_csv_path = r"F:\\SecurePig\\output\\activity_per_animal_per_hour_closeOly.csv"
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    animal_activity_table = defaultdict(dict)
    hours = list(range(9, 20))  # 09u t.e.m. 19u

    for hour in hours:
        print(f"Verwerken van uur {hour:02d}...")
        process_hour(hour, animal_activity_table)

    write_csv(animal_activity_table, output_csv_path, hours)
    print(f"Resultaat opgeslagen in: {output_csv_path}")
