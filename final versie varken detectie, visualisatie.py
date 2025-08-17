# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 18:52:54 2025

@author: chiel
"""

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from scipy.ndimage import label, find_objects, center_of_mass
import random

def fill_holes_in_islands(eroded_frame, closing_kernel_size):
    """
    Vult interne holtes op in de gevonden eilanden door middel van een krachtigere morphological closing en volledige vulling.
    """
    labeled_frame, num_labels = label(eroded_frame)
    filled_frame = np.zeros_like(labeled_frame)
    closing_kernel = np.ones((closing_kernel_size, closing_kernel_size), np.uint8)

    for label_index in range(1, num_labels + 1):
        mask = (labeled_frame == label_index).astype(np.uint8)

        # Sterke morphological closing met grotere kernel
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, closing_kernel, iterations=2)

        # Flood fill techniek om gaten volledig te dichten
        h, w = mask.shape
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(mask, flood_mask, (0, 0), 255)
        mask_filled = cv2.bitwise_not(mask)

        # Combineer het originele masker met de volledig opgevulde holtes
        filled_frame[mask_filled > 0] = label_index

    return filled_frame


#uitleg Deze functie verwijderd de te kleine eilanden na de labeling

def remove_small_islands(filled_frame, min_island_size):
    """
    Verwijdert eilanden (clusters) die kleiner zijn dan een bepaalde grootte.
    """
    objects = find_objects(filled_frame)
    cleaned_frame = filled_frame.copy()

    for i, obj in enumerate(objects):
        if obj is not None:
            island_size = np.sum(filled_frame[obj] == (i + 1))

            if island_size < min_island_size:
                cleaned_frame[obj][filled_frame[obj] == (i + 1)] = 0

    return cleaned_frame

def random_points_in_large_islands(cleaned_frame, large_island_size, min_distance, very_large_size, triple_min_distance):
    labeled_frame, num_labels = label(cleaned_frame)
    large_island_points = []
    triple_points = []
    small_island_centroids = []

    for label_index in range(1, num_labels + 1):
        island_mask = (labeled_frame == label_index)
        island_size = np.sum(island_mask)

        if island_size < large_island_size:   #1 pig
            centroid = center_of_mass(island_mask)
            small_island_centroids.append(centroid)

        points = np.argwhere(island_mask)
        if len(points) > 1:
            indices = np.random.choice(len(points), size=min(500, len(points)), replace=False)
            selected_points = points[indices]
            distances = np.sqrt(((selected_points[:, None, :] - selected_points[None, :, :]) ** 2).sum(axis=2))

            if island_size >= very_large_size:   #3 pigs
                found = False  # Voeg deze boolean toe om verder zoeken te stoppen zodra een trio gevonden is
                for i in range(len(selected_points)):
                    for j in range(i + 1, len(selected_points)):
                        for k in range(j + 1, len(selected_points)):
                            if (
                                distances[i, j] >= triple_min_distance and
                                distances[i, k] >= triple_min_distance and
                                distances[j, k] >= triple_min_distance
                            ):
                                triple_points.append((selected_points[i], selected_points[j], selected_points[k]))
                                found = True  # Markeer dat een trio is gevonden
                                break
                        if found: break  # Stop de volgende lussen ook
                    if found: break
            elif island_size >= large_island_size:   #2 pigs
                valid_pairs = np.argwhere(distances >= min_distance)
                if len(valid_pairs) > 0:
                    i, j = valid_pairs[0]
                    p1, p2 = selected_points[i], selected_points[j]
                    large_island_points.append((p1, p2))

    return large_island_points, triple_points, small_island_centroids


def pig_detection_with_erosion_and_split(npy_file, frame_number, quantile_value=0.99, erosion_kernel_size=3, min_island_size=200, large_island_size=7000):
    quantile_value=0.815 
    erosion_kernel_size=8 
    min_island_size=8000
    
    large_island_size=70000
    min_distance=240
    very_large_size=85000
    triple_min_distance=160
    closing_kernel_size= 15
    
    move_full_vid = np.load(npy_file)
    frame = move_full_vid[frame_number, :, :]

    threshold = np.quantile(frame, quantile_value)
    binary_frame = np.where(frame > threshold, 1, 0).astype(np.uint8)

    kernel = np.ones((erosion_kernel_size, erosion_kernel_size), np.uint8)
    eroded_frame = cv2.erode(binary_frame, kernel, iterations=1)

    filled_frame = fill_holes_in_islands(eroded_frame, closing_kernel_size)
    
    cleaned_frame = remove_small_islands(filled_frame, min_island_size)

    large_points, triple_points, centroids = random_points_in_large_islands(cleaned_frame, large_island_size, min_distance, very_large_size, triple_min_distance) 


    fig, (ax1, ax2, ax3, ax4, ax5) = plt.subplots(1, 5, figsize=(30, 6))
    ax1.imshow(binary_frame, cmap="gray")
    ax1.set_title("Binary Frame")

    ax2.imshow(eroded_frame, cmap="gray")
    ax2.set_title("Eroded Frame")

    ax3.imshow(filled_frame, cmap="nipy_spectral")
    ax3.set_title("Filled Frame")

    ax4.imshow(cleaned_frame, cmap="nipy_spectral")
    ax4.set_title("Cleaned Frame")

    ax5.imshow(cleaned_frame, cmap="nipy_spectral")
    

    if isinstance(large_points, list):
        for p1, p2 in large_points:
            ax5.plot(p1[1], p1[0], marker='o', color='red')
            ax5.plot(p2[1], p2[0], marker='o', color='red')

    if isinstance(triple_points, list):
        for p1, p2, p3 in triple_points:
            ax5.plot(p1[1], p1[0], marker='o', color='blue')
            ax5.plot(p2[1], p2[0], marker='o', color='blue')
            ax5.plot(p3[1], p3[0], marker='o', color='blue')

    if isinstance(centroids, list):
        for centroid in centroids:
            if centroid is not None:
                ax5.plot(centroid[1], centroid[0], marker='x', color='green')

    plt.show()
npy_path = r"C:/1AThesis/sliding window/Experiment2/D68VOGH31.20240415_131026_full.npy"
pig_detection_with_erosion_and_split(npy_path, frame_number=8)


#frame_number=1160
#frame_number=2700 en 2750 probleem maar bewegen toch ook nie echt? en van de meeste die beetje bewegen is der toch punt