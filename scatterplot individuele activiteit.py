import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

# Data
huidletsels = np.array([7, 4, 13, 21, 11, 19, 60, 12, 8, 25, 17, 27, 17, 18, 13, 14, 13, 8, 36, 26, 42, 29, 20, 15, 11, 2, 63, 27, 8, 65, 65, 41, 15, 21, 45, 28])
activiteit = np.array([296424218.3, 335441696.4, 316589559.9, 293197644.8, 235429179.4, 233428663.4, 214820486.4, 186463304.9, 
                       229479210.9, 171152365.3, 256623023.2, 289301708.2, 310045422.7, 272178487.6, 269374764.1, 205277097.8, 
                       135277358.9, 85084649.3, 97113425.45, 83168835.38, 32256256.55, 95645471.01, 141086917, 125215148.1, 
                       68349689.12, 137253137.4, 15129002.83, 193153370.4, 54841163.61, 42299044.84, 2524055.353, 23627580.09, 
                       58747021.62, 58656837.85, 138136925.3, 41391269.22])

# Regressie
slope, intercept, r_value, p_value, std_err = linregress(huidletsels, activiteit)
lijn_x = np.linspace(min(huidletsels), max(huidletsels), 100)
lijn_y = slope * lijn_x + intercept

# Plot
plt.figure(figsize=(10, 6))
plt.scatter(huidletsels, activiteit, color='blue', edgecolors='black', alpha=0.7, label='Waarnemingen')
plt.plot(lijn_x, lijn_y, color='black', linestyle='--', linewidth=2, label='Lineaire regressielijn')

# Labels en opmaak
plt.xlabel("Aantal huidletsels per zeug")
plt.ylabel("Individuele activiteit")
plt.title("Relatie tussen huidletsels en activiteit")
plt.grid(True)
plt.legend()
plt.tight_layout()


