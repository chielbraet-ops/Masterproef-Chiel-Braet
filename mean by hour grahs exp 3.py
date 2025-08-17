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
                    
                
                

                # Extract hour from filename
                parts = file.split("_")
                hour = parts[1]
                
                camera_day= parts[0].split(".")
                date_string=camera_day[1]
                date_format = datetime.strptime(date_string, '%Y%m%d').date()
                
                rest_camera=camera_day[0].split("H")
                camera=rest_camera[1]
                #### checken als volledig uur
                
                #overlopen meerdere keren zelfde uur met dag en camera 
                #de gelijkaardige open en verhoudingen berekenen en terug in lijst toevoegen als 1
                #de gebruikte in een skip lijst steken en dan bij echte bereken telkens checke als doc niet in skip lijst zit
                last_one=""
                list_of_double= []
                if file[0:21]=last_one:
                    last_one=file[0:21]
                    
                if not hour[-4:] == '0000': #problem uur is opgesplist
                    time_minute=int(hour[-4:-2])/60
                    time_second=int(hour[-2:])/60
                    time_of_total=time_minute+time_second/100
                    mean_piece = np.mean(data)*time_of_total
                    
                    last_one=hour_mean_list[-1]
                    =last_one[3]*(1-time_of_total)
                    
                else:
                    mean = np.mean(data)
                    hour_mean_list.append((camera,date_format,hour, mean))
            
            except Exception as e:
                print(f"Error loading file {file}: {e}")

    return hour_mean_list

mean_list = Activity_calculator("C:/1AThesis/sliding window/Experiment3/")


mean_list_21=[]
mean_list_22=[]
mean_list_23=[]
mean_list_24=[]
counter=0
for mean_hour in mean_list:
    if mean_hour[0]=="21":
        mean_list_21.append(mean_hour)
    if mean_hour[0]=="22":
        mean_list_22.append(mean_hour)        
    if mean_hour[0]=="23":
        mean_list_23.append(mean_hour)
    if mean_hour[0]=="24":
        mean_list_24.append(mean_hour)        
print (len(mean_list_21))
print (len(mean_list_22))
print (len(mean_list_23))
print (len(mean_list_24))

#finding faults in the hours beacause len of the camera's was'nt the same
bad=[]
for h in range(len(mean_list_24)):
    hh=h+1
    if (int(mean_list_24[h][2])/10000)+1==(int(mean_list_24[hh][2])/10000):
        print("oke")
    elif (int(mean_list_24[h][2])/10000)==19:
        print("ook oke") 
    else:
        print(mean_list_24[h])
        bad.append(mean_list_24[h])

#cam 21 dag 24 mist 19 u; dag 25 9,10 en 11u
#cam 23 mist op dag 19 18,19u; op dag 20 9,10,11,12,13u; dag 21 12u; mist nog steeds 2 ergens
#cam 24 mist op dag 26 15u en laatste 2 waarden zijn zelfde

nieuwe_waarde= (int(mean_list_21[87][3])+int(mean_list_21[86][3]))/2
nieuw=("21", "2024062",  )

total_mean_list=[]   
for mean_hour in range(188):
    total_mean= mean_list_21[mean_hour][3]+ mean_list_22[mean_hour][3]+ mean_list_23[mean_hour][3]+mean_list_24[mean_hour][3]
    hour=mean_list_21[mean_hour][2]
    day=mean_list_21[mean_hour][1]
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
plt.title('Bar Chart of Values for Each Hour Experiment 3')
plt.savefig('Values for Each Hour Experiment 3.png')
plt.show()             

hour="150024"
gedeelte=hour[-1:-2]     
