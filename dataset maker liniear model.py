# -*- coding: utf-8 -*-
"""
Created on Sun Jun 29 15:49:12 2025

@author: chiel
"""

import json
import numpy as np
import os
import csv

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
def compute_activity_stats(sec, bbox, activity_map):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = np.clip([x1, x2], 0, activity_map.shape[2]-1)
    y1, y2 = np.clip([y1, y2], 0, activity_map.shape[1]-1)

    region = activity_map[sec, y1:y2, x1:x2]
    mask_1 = region > 1.0
    mask_15 = region > 15.0

    total_activity = int(np.sum(region[mask_1], dtype=np.float32))
    high_activity = int(np.sum(region[mask_15], dtype=np.float32))

    return total_activity, high_activity

# === 3. DATASET OPBOUWEN VIA INTERACTIEVE INPUT ===
def build_dataset(pig_data, activity_map):
    data_rows = []
    print("\nVoer herhaaldelijk gegevens in als: <min_beg> <sec_beg> <min_end> <sec_end> <id1> <id2> <label (v/nv)>\nTyp 'stop' om te eindigen.\n")

    while True:
        user_input = input("Geef input: ")
        if user_input.lower() == 'stop':
            break

        try:
            min_beg, sec_beg, min_end, sec_end, id1, id2, label = user_input.strip().split()
            start_sec = int(min_beg) * 60 + int(sec_beg)
            end_sec = int(min_end) * 60 + int(sec_end)
            id1 = int(id1)
            id2 = int(id2)
            label = 1 if label == 'v' else 0
        except ValueError:
            print("Ongeldige input. Probeer opnieuw.")
            continue

        for sec in range(start_sec, end_sec + 1):
            pigs = pig_data.get(sec, [])
            pig1 = next((p for p in pigs if p["AnimalID"] == id1), None)
            pig2 = next((p for p in pigs if p["AnimalID"] == id2), None)

            if pig1 is None or pig2 is None:
                continue

            dist = int(np.linalg.norm(np.array(pig1["Center"]) - np.array(pig2["Center"])))
            act1, high1 = compute_activity_stats(sec, pig1["BBOX"], activity_map)
            act2, high2 = compute_activity_stats(sec, pig2["BBOX"], activity_map)

            act_totaal = act1 + act2
            hoge_act_totaal = high1 + high2
            act_dichtheid = act_totaal / (dist + 1)
            hoge_act_dichtheid = hoge_act_totaal / (dist + 1)

            data_rows.append({
                "tijd": f"{sec // 60:02d}:{sec % 60:02d}",
                "id1": id1,
                "id2": id2,
                "afstand": dist,
                "act1": act1,
                "act2": act2,
                "act_totaal": act_totaal,
                "hoge_act_totaal": hoge_act_totaal,
                "act_dichtheid": round(act_dichtheid, 2),
                "hoge_act_dichtheid": round(hoge_act_dichtheid, 2),
                "label": label
            })

    return data_rows

# === 4. PADEN EN RUN ===
json_path = r"F:\\SecurePig\\bboxes\\2_2024_06_17_08_0000_2.json"
activity_path = r"F:\\SecurePig\\fullMaps\\D68VOGH22.20240617_080000_full.npy"

pig_data = load_pig_data(json_path)
activity_map = load_activity_map(activity_path)

result_rows = build_dataset(pig_data, activity_map)

# === 5. OPSLAAN ALS CSV (APPEND ALS BESTAAT) ===
output_path = "interactie_dataset.csv"
fieldnames = [
    "tijd", "id1", "id2", "afstand", "act1", "act2",
    "act_totaal", "hoge_act_totaal", "act_dichtheid", "hoge_act_dichtheid", "label"
]

bestand_bestaat = os.path.isfile(output_path)

with open(output_path, "a", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    if not bestand_bestaat:
        writer.writeheader()
    writer.writerows(result_rows)

print("\nData toegevoegd aan 'interactie_dataset.csv'")
