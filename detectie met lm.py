# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 02:01:34 2025

@author: chiel
"""

import json
import numpy as np
import pandas as pd
import joblib

# === MODEL EN SCALER LADEN ===
model = joblib.load("varken_vechtmodel.pkl")
scaler = joblib.load("varken_scaler.pkl")

# === PATHS ===
json_path = r"F:\\SecurePig\\bboxes\\2_2024_06_17_10_0000_3.json"
activity_path = r"F:\\SecurePig\\fullMaps\\D68VOGH23.20240617_100000_full.npy"
output_path = "automatische_detectie.csv"

# === HULPFUNCTIES ===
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

def compute_activity_features(frame_idx, bbox, activity_map):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = np.clip([x1, x2], 0, activity_map.shape[2]-1)
    y1, y2 = np.clip([y1, y2], 0, activity_map.shape[1]-1)
    region = activity_map[frame_idx, y1:y2, x1:x2]

    totaal = np.sum(region)
    hoge_mask = region > 15
    hoge_totaal = np.sum(region[hoge_mask])
    dichtheid = totaal / ((y2 - y1 + 1) * (x2 - x1 + 1) + 1)
    hoge_dichtheid = hoge_totaal / ((y2 - y1 + 1) * (x2 - x1 + 1) + 1)

    return totaal, hoge_totaal, dichtheid, hoge_dichtheid

# === LADEN ===
pig_data = load_pig_data(json_path)
activity_map = load_activity_map(activity_path)

results = []

# === DETECTIE LOOP ===
for sec in range(min(3600, activity_map.shape[0])):
    pigs = pig_data.get(sec, [])
    for i in range(len(pigs)):
        for j in range(i + 1, len(pigs)):
            id1, center1, bbox1 = pigs[i]["AnimalID"], pigs[i]["Center"], pigs[i]["BBOX"]
            id2, center2, bbox2 = pigs[j]["AnimalID"], pigs[j]["Center"], pigs[j]["BBOX"]

            afstand = int(np.linalg.norm(np.array(center1) - np.array(center2)))
            act1, hoge1, dicht1, hoge_dicht1 = compute_activity_features(sec, bbox1, activity_map)
            act2, hoge2, dicht2, hoge_dicht2 = compute_activity_features(sec, bbox2, activity_map)

            feature_vector = pd.DataFrame([{
                "afstand": afstand,
                "act1": act1,
                "act2": act2,
                "act_totaal": act1 + act2,
                "hoge_act_totaal": hoge1 + hoge2,
                "act_dichtheid": dicht1 + dicht2,
                "hoge_act_dichtheid": hoge_dicht1 + hoge_dicht2
            }])

            # === PREDICTIE ===
            scaled = scaler.transform(feature_vector)
            prediction = model.predict(scaled)[0]

            if prediction == 1:
                minute = sec // 60
                second = sec % 60
                results.append({
                    "time": f"{minute:02d}:{second:02d}",
                    "id1": id1,
                    "id2": id2
                })

# === RESULTAAT OPSLAAN ===
pd.DataFrame(results).to_csv(output_path, index=False)
print(f"✅ {len(results)} vechtmomenten voorspeld en opgeslagen in {output_path}")
