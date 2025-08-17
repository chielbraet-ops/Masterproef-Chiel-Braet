                    # -*- coding: utf-8 -*-
"""
Created on Tue Jun 24 16:04:34 2025

@author: chiel
"""

import json
import cv2
import random

# ---------- 1. JSON inlezen ----------
def load_pig_data(path):
    """Return dict {second: [ {AnimalID, BBOX, Center}, … ] }."""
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

# ---------- 2. 10 willekeurige secondes kiezen ----------
def pick_random_seconds(video_path, n=10):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        cap.release()
        raise ValueError("Kon FPS niet ophalen uit video. Controleer of het videopad correct is.")

    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    max_second = int(frame_count // fps)
    cap.release()

    # eventueel random.seed(...) toevoegen voor reproduceerbaarheid
    n = min(n, max_second + 1)
    return sorted(random.sample(range(max_second + 1), k=n))


# ---------- 3. Frames tonen ----------
def show_random_frames(video_path, pig_data, seconds_list, lead_seconds=0):
    cap = cv2.VideoCapture(video_path)
    idx = 0  # index in seconds_list

    while True:
        sec = seconds_list[idx]
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ret, frame = cap.read()
        if not ret:
            print(f"Geen frame op seconde {sec}")
            break

        # annotaties (met offset)
        ann_sec = sec + lead_seconds
        if ann_sec in pig_data:
            for pig in pig_data[ann_sec]:
                x1, y1, x2, y2 = [int(c * 2) for c in pig["BBOX"]]
                cx, cy         = [int(c * 2) for c in pig["Center"]]
                aid            = pig["AnimalID"]

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,255), 2)
                cv2.circle(frame, (cx, cy), 4, (0,0,255), -1)
                cv2.putText(frame, str(aid), (cx, cy-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        title = (f"Random frame {idx+1}/{len(seconds_list)} | "
                 f"sec={sec} | lead={lead_seconds} "
                 "(spatie=vlg, v=vor, s=stop)")
        cv2.imshow(title, frame)

        key = cv2.waitKey(0)
        cv2.destroyAllWindows()        # sluit het oude venster

        if key == ord('s'):
            break
        elif key == ord(' ') and idx < len(seconds_list)-1:
            idx += 1
        elif key == ord('v') and idx > 0:
            idx -= 1
        # andere toetsen: niets doen

    cap.release()

# ---------- 4. Hoofduitvoering ----------
json_path = r"F:\SecurePig\bboxes\3_2024_04_15_14_0000_4.json"
video_path = r"F:\SecurePig\videos\Experiment 2\D68VOGH34.20240415_140000.mp4"


lead_seconds = -4       # annotaties lopen 4 s achter
random_seconds = pick_random_seconds(video_path, n=10)

pig_data = load_pig_data(json_path)
show_random_frames(video_path, pig_data, random_seconds, lead_seconds)
 