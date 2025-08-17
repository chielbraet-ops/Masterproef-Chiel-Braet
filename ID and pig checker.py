import json
import cv2

def load_pig_data(path):
    """Laadt JSON-data van varkens (id, bbox, center) per seconde."""
    with open(path, 'r') as f:
        json_data = json.load(f)

    data_per_second = {}

    for second_str, pigs in json_data.items():
        second = int(second_str)
        data_per_second[second] = []

        for pig_data in pigs.values():
            if (
                pig_data.get("AnimalID") is not None and
                pig_data.get("BBOX") is not None and
                pig_data.get("Center") is not None
            ):
                data_per_second[second].append({
                    "AnimalID": pig_data["AnimalID"],
                    "BBOX": pig_data["BBOX"],
                    "Center": pig_data["Center"]
                })

    return data_per_second


def show_video_with_annotations(video_path, pig_data, lead_seconds=-10): #lead of annotation
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    max_second = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // fps)
    second = 0

    while True:
        # Ga naar juiste timestamp in ms
        cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ret, frame = cap.read()
        if not ret:
            print(f"Geen frame gevonden op seconde {second}.")
            break

        # Haal annotaties van 'second + lead_seconds' op
        annotation_second = second + lead_seconds
        if annotation_second in pig_data:
            for pig in pig_data[annotation_second]:
                # Coördinaten verdubbelen (origineel formaat)
                x1, y1, x2, y2 = [int(c * 2) for c in pig["BBOX"]]
                cx, cy = [int(c * 2) for c in pig["Center"]]
                animal_id = pig["AnimalID"]

                # BBOX (rood)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                # Center (rode bol)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                # ID boven center (vetgroen)
                cv2.putText(
                    frame,
                    str(animal_id),
                    (cx, cy - 10),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    color=(0, 255, 0),
                    thickness=2
                )

        cv2.imshow(f"Annotaties (spatie = +1s, v = -1s, s = stop) | lead = {lead_seconds}", frame)

        key = cv2.waitKey(0)

        if key == ord('s'):
            break
        elif key == ord(' '):  # Spatie → volgende seconde
            if second < max_second:
                second += 1
        elif key == ord('v'):  # v → vorige seconde
            if second > 0:
                second -= 1

    cap.release()
    cv2.destroyAllWindows()


# === Instellingen ===
json_path  = r"F:\SecurePig\bboxes\2_2024_06_17_09_0000_1.json"
video_path = r"F:\SecurePig\videos\Experiment 3\D68VOGH21.20240617_090000.mp4"

# Hoeveel seconden annotatie laten achterlopen omdat vid stuk overslaat/gaat voorlopen = sec weg in video
lead_seconds = -4

# === Uitvoeren ===
pig_data = load_pig_data(json_path)
show_video_with_annotations(video_path, pig_data, lead_seconds)

  