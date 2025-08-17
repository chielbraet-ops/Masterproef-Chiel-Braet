# -*- coding: utf-8 -*-
"""
Created on Mon Jul 14 10:27:28 2025

@author: chiel
"""

import numpy as np
from scipy.stats import shapiro

# === 1. DATA INVOEREN ===
# Dataset: 36 paren
x_vals = [
    7, 4, 13, 21, 11, 19, 60, 12, 8, 25, 17, 27, 17, 18, 13, 14, 13, 8, 36, 26,
    42, 29, 20, 15, 11, 2, 63, 27, 8, 65, 65, 41, 15, 21, 45, 28
]

y_vals = [
    296424218.3, 335441696.4, 316589559.9, 293197644.8, 235429179.4, 233428663.4,
    214820486.4, 186463304.9, 229479210.9, 171152365.3, 256623023.2, 289301708.2,
    310045422.7, 272178487.6, 269374764.1, 205277097.8, 135277358.9, 85084649.3,
    97113425.45, 83168835.38, 32256257.55, 95645471.01, 141086917, 125215148.1,
    68349689.12, 137253137.4, 15129002.83, 193153370.4, 54841163.61, 42299044.84,
    2524055.353, 23627580.09, 58747021.62, 58656837.85, 138136925.3, 41391269.22
]

# === 2. SHAPIRO-WILK TEST ===
stat_x, p_x = shapiro(x_vals)
stat_y, p_y = shapiro(y_vals)

print("Shapiro-Wilk Test:")
print(f"X-kolom: statistiek = {stat_x:.4f}, p-waarde = {p_x:.4f}")
print(f"Y-kolom: statistiek = {stat_y:.4f}, p-waarde = {p_y:.4f}")

# Interpretatie
alpha = 0.05
print("\nInterpretatie:")
if p_x > alpha:
    print("✅ X lijkt normaal verdeeld (p > 0.05)")
else:
    print("❌ X wijkt significant af van normale verdeling (p ≤ 0.05)")

if p_y > alpha:
    print("✅ Y lijkt normaal verdeeld (p > 0.05)")
else:
    print("❌ Y wijkt significant af van normale verdeling (p ≤ 0.05)")


from scipy.stats import spearmanr

# Bereken Spearman correlatie
corr, p_value = spearmanr(x_vals, y_vals)

print(f"Spearman correlatiecoëfficiënt: {corr:.4f}")
print(f"p-waarde: {p_value:.4f}")

# Interpretatie
if p_value < 0.05:
    print("❗ Statistisch significante correlatie (p ≤ 0.05)")
else:
    print("ℹ️ Geen significante correlatie (p > 0.05)")
