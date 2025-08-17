# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 00:20:30 2025

@author: chiel
"""

import pandas as pd

# === 1. DATA LADEN ===
df = pd.read_csv("interactie_dataset.csv")

# === 2. AANTAL VOORBEELDEN PER CATEGORIE ===
class_counts = df["label"].value_counts()
print("Aantal voorbeelden per klasse:")
print(class_counts)
print()

# === 3. MEDIAAN VAN PARAMETERS PER KLASSE ===
feature_cols = [
    "afstand", "act1", "act2",
    "act_totaal", "hoge_act_totaal",
    "act_dichtheid", "hoge_act_dichtheid"
]

# Mooie weergave met pandas
pd.set_option("display.float_format", "{:.3f}".format)  # afronding op 3 decimalen
pd.set_option("display.max_columns", None)  # toon alle kolommen
pd.set_option("display.width", None)        # geen automatische afkapping

print("Mediaan per parameter per klasse:\n")
medians = df.groupby("label")[feature_cols].median()
print(medians.to_string())
