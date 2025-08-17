# -*- coding: utf-8 -*-
"""
Created on Sun Jun 29 00:52:50 2025

@author: chiel
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Pad naar het mapsfull bestand
mapsfull_path = r"F:\\SecurePig\\fullMaps\\D68VOGH23.20240617_100000_full.npy"

# Laad mapsfull
mapsfull = np.load(mapsfull_path)

# Geef hier het gewenste frame-nummer in
frame_number = 500  # voorbeeld

# Controleer of het frame binnen de grenzen ligt
if frame_number < 0 or frame_number >= mapsfull.shape[0]:
    raise IndexError(f"Frame {frame_number} ligt buiten het bereik (0 - {mapsfull.shape[0]-1}).")

# Selecteer het frame
frame = mapsfull[frame_number]

# Plot het frame als heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(frame, cmap="viridis")  # Je kunt ook "hot", "coolwarm", "plasma", ... proberen
plt.title(f"Heatmap - Frame {frame_number}")
plt.xlabel("X")
plt.ylabel("Y")
plt.tight_layout()
plt.show()
