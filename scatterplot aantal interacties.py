# -*- coding: utf-8 -*-
"""
Created on Tue Aug 12 11:35:36 2025

@author: chiel
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, rankdata, linregress

# Data
huidletsels = np.array([7, 4, 13, 21, 11, 19, 60, 12, 8, 25, 17, 27, 17, 18, 13, 14, 13, 8, 36, 26, 42, 29, 20, 15, 11, 2, 63, 27, 8, 65, 65, 41, 15, 21, 45, 28])
aantal_interacties = np.array([73,83,77,107,52,58,51,38,63,40,47,31,84,82,62,36,41.5,24.7,50.9,40,72,43.6,29.1,35.6,45.1,38.5,40.7,29.8,58.2,59.6,48.7,53.8,33.5,40.7,56.7,37.1])

# Rangen berekenen (Spearman werkt met rangen)
rangen_huidletsels = rankdata(huidletsels)
rangen_interacties = rankdata(aantal_interacties)

# Spearman correlatie
rho, p_value = spearmanr(huidletsels, aantal_interacties)

# Regressie op rangen (ter visualisatie)
slope, intercept, _, _, _ = linregress(rangen_huidletsels, rangen_interacties)
lijn_x = np.linspace(min(rangen_huidletsels), max(rangen_huidletsels), 100)
lijn_y = slope * lijn_x + intercept

# Plot
plt.figure(figsize=(10, 6))
plt.scatter(rangen_huidletsels, rangen_interacties, color='blue', edgecolors='black', alpha=0.7, label='Waarnemingen')
plt.plot(lijn_x, lijn_y, color='black', linestyle='--', linewidth=2, label='Spearman regressielijn')

# Labels en titel
plt.xlabel("Aantal huidletsels")
plt.ylabel("Aantal intensieve interacties")
plt.title("Relatie tussen huidletsels en intensieve interacties")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
