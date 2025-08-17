# -*- coding: utf-8 -*-
"""
Created on Mon Apr 28 23:52:37 2025

@author: chiel
"""

import numpy as np
import matplotlib.pyplot as plt

def plot_heatmap_of_frame(npy_file, start_frame=0, num_frames=10, vmin=-8, vmax=150):
    # Load the npy file
    move_full_vid = np.load(npy_file)
    
    # Controleer of er genoeg frames zijn
    if start_frame + num_frames > move_full_vid.shape[0]:
        print(f"Warning: Video contains only {move_full_vid.shape[0]} frames.")
        num_frames = move_full_vid.shape[0] - start_frame
    
    # Plot de heatmaps
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))  # 2 rijen, 5 kolommen
    axes = axes.flatten()  # Maak het 1D voor makkelijke iteratie

    for i in range(num_frames):
        frame = move_full_vid[start_frame + i, :, :].astype(np.float32)
        
        im = axes[i].imshow(frame, cmap='hot', vmin=vmin, vmax=vmax)
        axes[i].set_title(f"Frame {start_frame + i}")
        axes[i].axis('off')

    plt.tight_layout()
    
    # Voeg een enkele colorbar toe rechts
    cbar = fig.colorbar(im, ax=axes, orientation='vertical', fraction=0.02, pad=0.04)
    cbar.set_label('Intensity')
    
    plt.show()

# 📌 Voorbeeld gebruik:
npy_path = r"F:\SecurePig\fullMaps\D68VOGH23.20240617_100000_full.npy" 
plot_heatmap_of_frame(npy_path, start_frame=0, num_frames=8, vmin=1, vmax=200)


import numpy as np
import matplotlib.pyplot as plt

def plot_heatmap_of_frames(npy_file, start_frame=0, num_frames=4, vmin=1, vmax=200):
    # Load the npy file
    move_full_vid = np.load(npy_file)
    
    # Controleer of er genoeg frames zijn
    if start_frame + num_frames > move_full_vid.shape[0]:
        print(f"Waarschuwing: Bestand bevat slechts {move_full_vid.shape[0]} frames.")
        num_frames = move_full_vid.shape[0] - start_frame

    # Stel subplot in voor 1 rij van 4 heatmaps
    fig, axes = plt.subplots(1, num_frames, figsize=(16, 4))
    
    # Zorg dat axes een lijst is
    if num_frames == 1:
        axes = [axes]

    for i in range(num_frames):
        frame = move_full_vid[start_frame + i, :, :].astype(np.float32)
        im = axes[i].imshow(frame, cmap='inferno', vmin=vmin, vmax=vmax) #of hot gebruike
        axes[i].set_title(f"Frame {start_frame + i}", fontsize=10)
        axes[i].axis('off')


    plt.tight_layout()
    plt.show()

# 📌 Voorbeeldgebruik:
npy_path = r"F:\SecurePig\fullMaps\D68VOGH23.20240617_100000_full.npy" 
plot_heatmap_of_frames(npy_path, start_frame=700, num_frames=4, vmin=0, vmax=50)
