import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import morphology, measure
from sklearn.cluster import KMeans

def pig_mask(frame):
    """
    Create a binary mask to detect pigs based on optical flow intensity.
    Returns the mask and the downscaled frame.
    """

    # Zorg dat de data van het juiste type is
    frame = frame.astype(np.float32)

    # Resize
    smaller_frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    

    # Segmentatie
    high = smaller_frame > 4
    high_m = morphology.binary_closing(high, selem=morphology.disk(38))
    high_m = morphology.remove_small_objects(high_m, 100)

    medium = smaller_frame > 1.5
    medium_m = morphology.binary_closing(medium, selem=morphology.disk(50))
    medium_m = morphology.remove_small_objects(medium_m, 625)

    mask = high_m | medium_m
    return mask, smaller_frame

def get_pig_coordinates(mask, smaller_frame, single_pig_area):
    """
    Extract pig centroids from the binary mask.
    Returns coordinates for 1 frame.
    """
    labeled = measure.label(mask)
    coordinates = []
    clusters = np.array([])  # default if no clustering is needed
    n_pigs = 0

    for i in range(1, labeled.max() + 1):
        if np.sum(labeled == i) < single_pig_area:
            centroid = measure.centroid(labeled == i)
            coordinates.append([round(centroid[1], 2), round(centroid[0], 2)])
            n_pigs += 1
        else:
            refined_mask = (labeled == i) & (smaller_frame > 0.5)
            n_estimated = max(1, np.sum(refined_mask) // single_pig_area)
            X = np.stack(np.nonzero(refined_mask), axis=1).astype(float)

            if len(X) >= n_estimated:
                kmeans = KMeans(n_clusters=n_estimated, random_state=0)
                kmeans.fit(X)
                for center in kmeans.cluster_centers_:
                    coordinates.append([round(center[1], 2), round(center[0], 2)])
                clusters = kmeans.labels_
                n_pigs += n_estimated

    return coordinates, clusters, n_pigs

def process_frames(npy_path, max_frames, single_pig_area):
    """
    Process frames and return a 3D list of pig coordinates per frame:
    dim 0 = time, dim 1 = pig, dim 2 = [x, y]
    """
    frames = np.load(npy_path)
    n_frames_total = min(len(frames), max_frames)
    all_coords = [[] for _ in range(n_frames_total)]

    for idx in range(n_frames_total):
        frame = frames[idx]
        mask, smaller_frame = pig_mask(frame)
        coordinates, _, _ = get_pig_coordinates(mask, smaller_frame, single_pig_area)
        all_coords[idx] = coordinates

    return all_coords

def plot_detected_pigs_from_coords(npy_path, pig_positions_path, save_dir, max_frames=10):
    os.makedirs(save_dir, exist_ok=True)

    # Laad data
    OF_data = np.load(npy_path)
    pig_positions = np.load(pig_positions_path, allow_pickle=True)

    for idx in range(min(max_frames, len(pig_positions))):
        frame = OF_data[idx].astype(np.float32)
        frame /= np.max(frame)  # Normaliseer voor visualisatie

        coords = pig_positions[idx]
        n_pigs = len(coords)

        fig, ax = plt.subplots()
        ax.imshow(frame, cmap='hot')

        
        ax.axis('off')

        filename = f"frame_{idx}_pigs_{n_pigs}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, bbox_inches='tight')
        plt.show()  # <- toont de plot interactief
        

npy_path = r"C:/1AThesis/sliding window/Experiment2/D68VOGH31.20240415_131026_full.npy"
save_path = r"C:/1AThesis/sliding window/Experiment2"

single_pig_area = 6250
max_frames = 2

# Verwerk en sla posities op
pig_positions = process_frames(npy_path, max_frames, single_pig_area)
print(pig_positions)

# Save als .npy
pig_positions_path = os.path.join(save_path, "pig_positions.npy")
np.save(pig_positions_path, np.array(pig_positions, dtype=object))

# Plot en sla figuren op
plot_detected_pigs_from_coords(npy_path, pig_positions_path, save_path, max_frames)

