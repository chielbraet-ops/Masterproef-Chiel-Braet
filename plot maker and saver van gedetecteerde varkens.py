# -*- coding: utf-8 -*-
"""
Created on Fri May  2 14:18:16 2025

@author: chiel
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import morphology, measure
from sklearn.cluster import KMeans

def pig_mask(OF_frame):
    high = OF_frame > 4
    high_m = morphology.binary_closing(high, selem=morphology.disk(75))
    high_m = morphology.remove_small_objects(high_m, 400)

    medium = OF_frame > 1.5
    medium_m = morphology.binary_closing(medium, selem=morphology.disk(50))
    medium_m = morphology.remove_small_objects(medium_m, 2500)

    low = OF_frame > 0.5
    low_m = morphology.remove_small_objects(low, 100)
    low_m = morphology.binary_closing(low_m, selem=morphology.disk(50))
    low_m = morphology.remove_small_objects(low_m, 5000)

    mask = high_m | medium_m
    return mask

def get_pig_coordinates(mask, OF_frame, single_pig_area=25000):
    labeled = measure.label(mask)
    coordinates = []
    clusters = np.array([])
    n_pigs = 0

    for i in range(1, labeled.max() + 1):
        if np.sum(labeled == i) < single_pig_area:
            coordinates.append(measure.centroid(labeled == i).reshape((1, 2)))
            n_pigs += 1
        else:
            refined_mask = (labeled == i) & (OF_frame > 0.5)
            n_estimated = max(1, np.sum(refined_mask) // single_pig_area)
            X = np.stack(np.nonzero(refined_mask), axis=1).astype(float)
            if len(X) >= n_estimated:
                kmeans = KMeans(n_clusters=n_estimated, random_state=0)
                kmeans.fit(X)
                coordinates.append(kmeans.cluster_centers_)
                clusters = kmeans.labels_
                n_pigs += n_estimated

    coord_all = np.concatenate(coordinates) if coordinates else np.empty((0, 2))
    return coord_all, clusters, n_pigs

def process_frames(npy_path, max_frames=10, single_pig_area=25000):
    OF = np.load(npy_path)
    n_frames_total = min(len(OF), max_frames)
    all_halved_coords = []

    for idx in range(n_frames_total):
        OF_frame = OF[idx]
        mask = pig_mask(OF_frame)
        coord_all, _, _ = get_pig_coordinates(mask, OF_frame, single_pig_area)
        halved_coords = [[round(x / 2, 2), round(y / 2, 2)] for y, x in coord_all]
        all_halved_coords.append(halved_coords)

    return all_halved_coords

def process_frames_and_save_plots(npy_path, max_frames=10, single_pig_area=25000,
                                   save_dir=r"C:\1AThesis\ID pig\FIG Detected Pig"):
    os.makedirs(save_dir, exist_ok=True)
    OF_data = np.load(npy_path)
    pig_positions = process_frames(npy_path, max_frames, single_pig_area)

    # Unieke run-ID bepalen
    existing_files = [f for f in os.listdir(save_dir) if f.endswith(".png")]
    used_runs = [int(f.split("_")[0]) for f in existing_files if f.split("_")[0].isdigit()]
    run_id = max(used_runs, default=0) + 1

    for idx in range(min(max_frames, len(OF_data))):
        frame = OF_data[idx].astype(np.float32)
        frame /= np.max(frame)
        fig, ax = plt.subplots()
        ax.imshow(frame, cmap='gray')

        coords = pig_positions[idx]
        n_pigs = len(coords)
        if coords:
            xs, ys = zip(*coords)
            xs = [x * 2 for x in xs]
            ys = [y * 2 for y in ys]
            ax.plot(xs, ys, 'ro')

        ax.set_title(f"Detected pigs - Frame {idx}")
        ax.axis('off')

        filename = f"{run_id}_frame_{idx}_pigs_{n_pigs}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
npy_path = r"C:/1AThesis/sliding window/Experiment2/D68VOGH31.20240415_131026_full.npy"
process_frames_and_save_plots(npy_path, max_frames=100)
