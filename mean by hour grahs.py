# -*- coding: utf-8 -*-
"""
Created on Thu Mar 13 16:50:08 2025

@author: chiel
"""

import cv2
import numpy as np
import os
from os.path import exists
from glob import glob
import glob
import json

import multiprocessing as mp
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.dates as md
from scipy.signal import savgol_filter
import cv2
from datetime import datetime, timedelta
import glob
import os

import glob
import os
import pickle



def Activity_calculator(folder_path):
    # Controleer of de directory bestaat
    if not os.path.exists(folder_path):
        print(f"Error: Directory '{folder_path}' does not exist!")
        return []

    files_list = os.listdir(folder_path)

    # wd setting
    os.chdir(folder_path)  

    hour_mean_list = []

    for file in files_list:
        if file.endswith("_mean.npy"):  # Alleen bestanden met '_mean.npy' verwerken
            try:
                # Controleer of het bestand een pickle-bestand is
                if file.endswith(".pkl"):
                    # Als het een pickle-bestand is, gebruik np.load met allow_pickle=True
                    data = np.load(file, allow_pickle=True)
                    print("Loaded pickle data.")
                else:
                    # Als het geen pickle-bestand is, gebruik np.load met allow_pickle=False
                    data = np.load(file, allow_pickle=False)
                    
                
                mean = np.mean(data)

                # Extract hour from filename
                parts = file.split("_")
                hour = parts[1]
                
                camera_day= parts[0].split(".")
                date_string=camera_day[1]
                date_format = datetime.strptime(date_string, '%Y%m%d').date()
                
                rest_camera=camera_day[0].split("H")
                camera=rest_camera[1]
                hour_mean_list.append((camera,date_format,hour, mean))
            
            except Exception as e:
                print(f"Error loading file {file}: {e}")

    return hour_mean_list

mean_list = Activity_calculator("C:/1AThesis/sliding window/Experiment2/")


mean_list_31=[]
mean_list_32=[]
mean_list_33=[]
mean_list_34=[]
counter=0
for mean_hour in mean_list:
    if mean_hour[0]=="31":
        mean_list_31.append(mean_hour)
    if mean_hour[0]=="32":
        mean_list_32.append(mean_hour)        
    if mean_hour[0]=="33":
        mean_list_33.append(mean_hour)
    if mean_hour[0]=="34":
        mean_list_34.append(mean_hour)        
print (len(mean_list_31))
print (len(mean_list_32))
print (len(mean_list_33))
print (len(mean_list_34))
   
total_mean_list=[]   
for mean_hour in range(len(mean_list_31)):
    total_mean= mean_list_31[mean_hour][3]+ mean_list_32[mean_hour][3]+ mean_list_33[mean_hour][3]+mean_list_34[mean_hour][3]
    hour=mean_list_31[mean_hour][2]
    day=mean_list_31[mean_hour][1]
    total_mean_list.append((total_mean,hour,day))
print(total_mean_list)



# Extract the first value from each tuple
values = [t[0] for t in total_mean_list]

# Determine the y-axis limit (1.5 times the maximum value)
y_limit = 1.2 * max(values)

# Plot the bar chart
plt.figure(figsize=(10, 6))
plt.bar(range(len(values)), values)
plt.ylim(0, y_limit)
plt.xlabel('Hour')
plt.ylabel('Value')
plt.title('Bar Chart of Values for Each Hour Experiment 2')
plt.savefig('Values for Each Hour Experiment 2.png')
plt.show()                           