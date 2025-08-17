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


def show_video_with_annotations(video_path, pig_data):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    max_second = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // fps)
    second = 0

    while True:
        cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ret, frame = cap.read()
        if not ret:
            print(f"Geen frame gevonden op seconde {second}.")
            break

        annotation_second = second + 1  # annotaties lopen voor

        if annotation_second in pig_data:
            for pig in pig_data[annotation_second]:
                x1, y1, x2, y2 = [int(coord * 2) for coord in pig["BBOX"]]
                cx, cy = [int(coord * 2) for coord in pig["Center"]]
                animal_id = pig["AnimalID"]

                # BBOX
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                # Center
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                # ID
                cv2.putText(
                    frame,
                    str(animal_id),
                    (cx, cy - 10),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    color=(0, 255, 0),
                    thickness=2
                )

        cv2.imshow("Annotaties per seconde (spatie = volgende, v = vorige, s = stop)", frame)

        key = cv2.waitKey(0)

        if key == ord('s'):
            break
        elif key == ord(' '):  # spatie → volgende
            if second < max_second - 1:
                second += 1
        elif key == ord('v'):  # v → vorige
            if second > 0:
                second -= 1

    cap.release()
    cv2.destroyAllWindows()


# === Padinstellingen ===
json_path = r"F:\SecurePig\bboxes\3_2024_04_15_10_0000_1.json"
video_path = r"F:\SecurePig\videos\Experiment 2\D68VOGH31.20240415_100000.mp4"

# === Uitvoeren ===
pig_data = load_pig_data(json_path)
show_video_with_annotations(video_path, pig_data)
