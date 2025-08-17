from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
from collections import defaultdict
import os
# === 1. DATA LADEN ===
def load_pig_data(json_path):
    json_path = Path(json_path)
    print(f"[LOAD] Laden van bbox data: {json_path}")
    if not json_path.exists():
        raise FileNotFoundError(f"BBOX-bestand bestaat niet: {json_path}")
    with json_path.open('r', encoding='utf-8') as f:
        raw = json.load(f)
    data = {}
    for sec_str, pigs in raw.items():
        sec = int(sec_str)
        data[sec] = [
            {"AnimalID": p["AnimalID"], "BBOX": p["BBOX"], "Center": p["Center"]}
            for p in pigs.values()
            if p.get("AnimalID") is not None and p.get("BBOX") and p.get("Center")
        ]
    print(f"[LOAD] {len(data)} seconden met data geladen uit bbox bestand")
    return data

def load_activity_map(activity_path):
    activity_path = Path(activity_path)
    print(f"[LOAD] Laden van activiteitsmap: {activity_path}")
    if not activity_path.exists():
        raise FileNotFoundError(f"Activiteitsbestand bestaat niet: {activity_path}")
    data = np.load(activity_path).astype(np.float32)
    print(f"[LOAD] Activiteitsmap shape: {data.shape}")
    return data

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

# === 4. BESTANDEN GROEPEREN PER UUR EN CAMERA ===
def group_files_by_hour(fullmaps_dir, bbox_dir):
    print("[GROUP] Groeperen van bestanden per uur en camera")
    fullmaps_dir = Path(fullmaps_dir)
    bbox_dir = Path(bbox_dir)

    activity_by_hour_cam = defaultdict(lambda: defaultdict(list))
    bbox_by_hour_cam = defaultdict(lambda: defaultdict(str))

    for f in fullmaps_dir.iterdir():
        if not f.name.endswith("_full.npy"):
            continue
        match = re.match(r"D68VOGH(\d{2})\.(\d{8})_(\d{6})_full.npy", f.name)
        if not match:
            continue
        cam, date, time = match.groups()
        hour = time[:2]
        activity_by_hour_cam[hour][cam].append(str(f))

    for f in bbox_dir.iterdir():
        if not f.name.endswith(".json"):
            continue
        match = re.match(r"3_(\d{4})_(\d{2})_(\d{2})_(\d{2})_\d{4}_(\d).json", f.name)
        if not match:
            continue
        y, m, d, hour, cam = match.groups()
        bbox_by_hour_cam[hour][cam] = str(f)

    print(f"[GROUP] Groepering klaar: {len(activity_by_hour_cam)} uren gevonden")
    return activity_by_hour_cam, bbox_by_hour_cam

# === 5. ALLES VERWERKEN EN RESULTATEN OPSLAAN ===
def process_all(fullmaps_dir, bbox_dir, output_excel):
    activity_by_hour_cam, bbox_by_hour_cam = group_files_by_hour(fullmaps_dir, bbox_dir)
    hours = sorted(activity_by_hour_cam.keys())

    result_rows = []
    interaction_per_pig = defaultdict(int)  # Telt totaal aantal interacties per varken over alle uren
    interaction_per_pig_per_hour = defaultdict(lambda: defaultdict(int))  # per uur per varken

    for hour in hours:
        print(f"\n[PROCESS] Verwerken van uur {hour}")
        total_groups = 0
        pig_interactions_this_hour = defaultdict(int)  # tijdelijk per uur

        for cam in ['1', '2', '3', '4']:
            cam_id = str(int(cam) + 30)  # Activiteitsbestanden hebben een andere cameracode
            bbox_file = bbox_by_hour_cam[hour].get(cam)
            if not bbox_file or not os.path.exists(bbox_file):
                print(f"  [SKIP] Geen bbox bestand voor cam {cam} uur {hour}")
                continue
            activity_files = activity_by_hour_cam[hour].get(cam_id, [])
            if not activity_files:
                print(f"  [SKIP] Geen activiteitsbestanden voor cam {cam_id} uur {hour}")
                continue

            print(f"  [RUN] Verwerken cam {cam} (activiteitscam {cam_id}), {len(activity_files)} bestanden")
            pig_data = load_pig_data(bbox_file)
            maps = [load_activity_map(p) for p in activity_files if os.path.exists(p)]
            maps = [m for m in maps if m is not None]
            if not maps:
                print(f"  [SKIP] Lege activiteitsdata cam {cam_id} uur {hour}")
                continue

            activity_map = np.concatenate(maps, axis=0)
            groepen = find_interactions(pig_data, activity_map, activity_files[0])
            print(f"  [RESULT] Interactiegroepen cam {cam} uur {hour}: {len(groepen)}")
            total_groups += len(groepen)

            # Tel interacties per varken voor deze cam en uur
            for groep in groepen:
                pair = groep["pair"]
                pig_interactions_this_hour[pair[0]] += 1
                pig_interactions_this_hour[pair[1]] += 1

        print(f"[TOTAL] Totaal interactiegroepen in uur {hour}: {total_groups}")

        # Update totaal per varken (over alle uren)
        for pig_id, count in pig_interactions_this_hour.items():
            interaction_per_pig[pig_id] += count
            interaction_per_pig_per_hour[hour][pig_id] += count

        result_rows.append({"Uur": hour, "AantalInteractiegroepen": total_groups})

    # Dataframe met totaal per uur
    df_totals = pd.DataFrame(result_rows).sort_values("Uur")

    # Dataframe per varken per uur, brede tabel maken
    df_pigs = pd.DataFrame.from_dict(interaction_per_pig_per_hour, orient='index').fillna(0).astype(int)
    df_pigs.index.name = "Uur"
    df_pigs = df_pigs.sort_index()

    # Opslaan in één Excelbestand met twee sheets
    with pd.ExcelWriter(output_excel) as writer:
        df_totals.to_excel(writer, sheet_name="Interactiegroepen_per_uur", index=False)
        df_pigs.to_excel(writer, sheet_name="Interacties_per_varken_per_uur")

    print(f"[SAVE] Excelbestand opgeslagen: {output_excel}")

# === 6. RUN CODE ===
if __name__ == "__main__":
    process_all(
        fullmaps_dir=Path(r"F:\SecurePig\fullMaps"),
        bbox_dir=Path(r"F:\SecurePig\bboxes"),
        output_excel=Path(r"F:\SecurePig\output\interacties_per_uur_en_varken.xlsx")
    )
