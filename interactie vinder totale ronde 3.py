# -*- coding: utf-8 -*-
"""
Created on Mon Aug 11 19:39:41 2025

@author: chiel
"""

import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict

# === 1. DATA LADEN ===
def load_pig_data(json_path):
    print(f"[LOAD] Laden van bbox data: {json_path}")
    try:
        with open(json_path, 'r') as f:
            raw = json.load(f)
    except Exception as e:
        print(f"  [ERROR] Kon bbox bestand niet laden: {e}")
        return {}

    data = {}
    for frame_str, pigs_dict in raw.items():
        frame = int(frame_str)
        pigs_in_frame = []
        for pig in pigs_dict.values():
            animal_id = pig.get("AnimalID")
            bbox = pig.get("BBOX")
            center = pig.get("Center")
            if animal_id is not None and bbox and center and len(bbox) == 4 and len(center) == 2:
                pigs_in_frame.append({"AnimalID": animal_id, "BBOX": bbox, "Center": center})
        if pigs_in_frame:
            data[frame] = pigs_in_frame
    print(f"  [LOAD] {len(data)} frames geladen met varkensdata")
    return data

def load_activity_map(activity_path):
    print(f"[LOAD] Laden van activiteitsmap: {activity_path}")
    if not os.path.exists(activity_path):
        print("  [ERROR] Activiteitsbestand niet gevonden")
        return None
    data = np.load(activity_path).astype(np.float32)
    print(f"  [LOAD] Activiteitsmap shape: {data.shape}")
    return data

# === 2. ACTIVITEIT IN BBOX BEREKENEN ===
def compute_activity_in_bbox(activity_frame_index, bbox, activity_map):
    if activity_map is None or activity_frame_index < 0 or activity_frame_index >= activity_map.shape[0]:
        return 0

    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = np.clip([x1, x2], 0, activity_map.shape[2]-1)
    y1, y2 = np.clip([y1, y2], 0, activity_map.shape[1]-1)

    region = activity_map[activity_frame_index, y1:y2, x1:x2]
    mask = region > 2.0
    total = np.sum(region[mask], dtype=np.float32)

    if not np.isfinite(total):
        return 0
    return int(total)

# === 3. INTERACTIE MOMENTEN ZOEKEN ===
def find_interactions(pig_data, activity_map, activity_path, max_minutes=60, dist_thresh=90, act_thresh=60000, min_interactions=3, interval_sec=6):
    basename = os.path.basename(activity_path).split("_full.npy")[0]
    raw_results = []

    print(f"[SEARCH] Zoeken naar interacties in {basename} (max {max_minutes} minuten)")

    for sec in range(min(max_minutes * 60, activity_map.shape[0])):
        pigs = pig_data.get(sec, [])
        for i in range(len(pigs)):
            for j in range(i+1, len(pigs)):
                id1, center1, bbox1 = pigs[i]["AnimalID"], pigs[i]["Center"], pigs[i]["BBOX"]
                id2, center2, bbox2 = pigs[j]["AnimalID"], pigs[j]["Center"], pigs[j]["BBOX"]

                pair = tuple(sorted((id1, id2)))
                dist = int(np.linalg.norm(np.array(center1) - np.array(center2)))

                if dist < dist_thresh:
                    act1 = compute_activity_in_bbox(sec, bbox1, activity_map)
                    act2 = compute_activity_in_bbox(sec, bbox2, activity_map)

                    if act1 > act_thresh and act2 > act_thresh:
                        raw_results.append({
                            "sec": sec,
                            "IDs": pair
                        })

    print(f"[SEARCH] Aantal ruwe interactiemomenten gevonden: {len(raw_results)}")

    # Cluster interacties per paar
    interactions_by_pair = defaultdict(list)
    for r in raw_results:
        interactions_by_pair[r["IDs"]].append(r)

    clustered_interactions = []
    for pair, moments in interactions_by_pair.items():
        moments.sort(key=lambda x: x["sec"])
        cluster = []
        start_time = -interval_sec - 1
        for moment in moments:
            if moment["sec"] - start_time > interval_sec:
                if len(cluster) >= min_interactions:
                    clustered_interactions.append({"pair": pair, "events": cluster})
                    print(f"[CLUSTER] Cluster toegevoegd: paar {pair} met {len(cluster)} events")
                cluster = [moment]
            else:
                cluster.append(moment)
            start_time = moment["sec"]
        if len(cluster) >= min_interactions:
            clustered_interactions.append({"pair": pair, "events": cluster})
            print(f"[CLUSTER] Cluster toegevoegd: paar {pair} met {len(cluster)} events")

    print(f"[RESULT] Totaal aantal interactiegroepen: {len(clustered_interactions)}")
    return clustered_interactions

# === 4. BESTANDSPAD GENEREREN VOOR EXPERIMENT 3 ===
def generate_file_paths_for_hour(hour):
    hour_str = f"{hour:02d}"
    bbox_files = []
    activity_files = []
    for cam in range(1, 5):  # cams 1–4
        bbox_path = fr"F:\SecurePig\bboxes\2_2024_06_17_{hour_str}_0000_{cam}.json"
        activity_path = fr"F:\SecurePig\fullMaps\D68VOGH2{cam}.20240617_{hour_str}0000_full.npy"
        bbox_files.append(bbox_path)
        activity_files.append(activity_path)
    return bbox_files, activity_files

# === 5. ALLES VERWERKEN EN RESULTATEN OPSLAAN ===
def process_all_experiment3(hours, output_excel):
    result_rows = []
    interaction_per_pig_per_hour = defaultdict(lambda: defaultdict(int))  # uur -> varken -> count

    for hour in hours:
        print(f"\n[PROCESS] Verwerken van uur {hour:02d}")
        total_groups_this_hour = 0
        pig_interactions_this_hour = defaultdict(int)

        bbox_files, activity_files = generate_file_paths_for_hour(hour)
        for bbox_file, activity_file in zip(bbox_files, activity_files):
            pig_data = load_pig_data(bbox_file)
            activity_map = load_activity_map(activity_file)
            if pig_data == {} or activity_map is None:
                print(f"  [SKIP] Bestand ontbreekt of leeg voor uur {hour:02d}")
                continue

            groepen = find_interactions(pig_data, activity_map, activity_file)
            print(f"  [RESULT] Interactiegroepen gevonden: {len(groepen)}")

            total_groups_this_hour += len(groepen)
            for groep in groepen:
                p1, p2 = groep["pair"]
                pig_interactions_this_hour[p1] += 1
                pig_interactions_this_hour[p2] += 1

        print(f"[TOTAL] Totaal interactiegroepen in uur {hour:02d}: {total_groups_this_hour}")
        # Update per uur per varken
        for pig_id, count in pig_interactions_this_hour.items():
            interaction_per_pig_per_hour[hour][pig_id] += count

        result_rows.append({"Uur": f"{hour:02d}", "AantalInteractiegroepen": total_groups_this_hour})

    df_totals = pd.DataFrame(result_rows).sort_values("Uur")
    df_pigs = pd.DataFrame.from_dict(interaction_per_pig_per_hour, orient="index").fillna(0).astype(int)
    df_pigs.index.name = "Uur"
    df_pigs = df_pigs.sort_index()

    with pd.ExcelWriter(output_excel) as writer:
        df_totals.to_excel(writer, sheet_name="Interactiegroepen_per_uur", index=False)
        df_pigs.to_excel(writer, sheet_name="Interacties_per_varken_per_uur")

    print(f"[SAVE] Excelbestand opgeslagen: {output_excel}")

# === 6. RUN CODE ===
if __name__ == "__main__":
    uren = list(range(9, 20))  # uren 09 tot 19
    output_path = r"F:\SecurePig\output\interacties_per_uur_en_varken_exp3.xlsx"
    process_all_experiment3(uren, output_path)
