# -*- coding: utf-8 -*-
"""
Created on Fri Mar 21 12:53:47 2025

@author: chiel
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.optimize import curve_fit

def Activity_calculator(folder_path):
    if not os.path.exists(folder_path):
        print(f"Error: Directory '{folder_path}' does not exist!")
        return []

    files_list = [file for file in os.listdir(folder_path) if file.endswith("_mean.npy")]
    files_list.sort() 

    day_camera_dict = defaultdict(lambda: defaultdict(list))
    
    for i, file in enumerate(files_list):
        file_path = os.path.join(folder_path, file)
        
        try:
            if file.endswith(".pkl"):
                data = np.load(file_path, allow_pickle=True)
            else:
                data = np.load(file_path, allow_pickle=False)
                
            mean = np.mean(data)
            file_parts = file.split("_")
            day_camera = file_parts[0]  
            camera_number = day_camera.split("VOGH")[1][:2]  
            date = day_camera.split(".")[1]  
            start_time = file_parts[1]  
            hour = start_time[:2]  
            
            if i + 1 < len(files_list):
                next_file_parts = files_list[i + 1].split("_")
                next_day_camera = next_file_parts[0]
                next_camera_number = next_day_camera.split("VOGH")[1][:2]
                next_date = next_day_camera.split(".")[1]
                next_start_time = next_file_parts[1]
            else:
                next_camera_number = camera_number
                next_date = date
                next_start_time = f"{str(int(hour) + 1).zfill(2)}0000"

            if next_camera_number != camera_number or next_date != date:
                next_start_time = f"{str(int(hour) + 1).zfill(2)}0000"

            start_dt = int(start_time[:2]) * 3600 + int(start_time[2:4]) * 60 + int(start_time[4:6])
            next_start_dt = int(next_start_time[:2]) * 3600 + int(next_start_time[2:4]) * 60 + int(next_start_time[4:6])
            duration = next_start_dt - start_dt

            day_camera_dict[(date, camera_number)][hour].append((mean, duration))
        
        except Exception as e:
            print(f"Error loading {file}: {e}")
    
    final_means = {}
    for (date, camera_number), hours in day_camera_dict.items():
        final_means[(date, camera_number)] = {}
        for hour, values in hours.items():
            total_weight = sum([duration for mean, duration in values])
            if total_weight > 0:
                weighted_mean = sum([mean * (duration / total_weight) for mean, duration in values])
                correctie_factor = 16 / 20
                final_means[(date, camera_number)][hour] = weighted_mean * correctie_factor

    return final_means

def combine_cameras(final_means):
    combined_results = defaultdict(dict)
    for (date, camera_number), hour_data in final_means.items():
        for hour, mean_value in hour_data.items():
            if hour not in combined_results[date]:
                combined_results[date][hour] = []
            combined_results[date][hour].append(mean_value)
    
    final_combined_means = {}
    for date, hour_data in combined_results.items():
        final_combined_means[date] = {}
        for hour, values in hour_data.items():
            final_combined_means[date][hour] = np.mean(values)
    return final_combined_means

def save_to_csv(final_means, final_combined_means, workdirectory):
    if not os.path.exists(workdirectory):
        os.makedirs(workdirectory)
    
    final_means_rows = []
    for (date, camera_number), hours in final_means.items():
        for hour, weighted_mean in hours.items():
            final_means_rows.append({
                "Date": date,
                "Camera": camera_number,
                "Hour": hour,
                "Weighted Mean": weighted_mean
            })

    final_means_df = pd.DataFrame(final_means_rows)
    final_means_df.to_csv(os.path.join(workdirectory, "final_means.csv"), index=False)
    
    final_combined_rows = []
    for date, hours in final_combined_means.items():
        for hour, combined_mean in hours.items():
            final_combined_rows.append({
                "Date": date,
                "Hour": hour,
                "Combined Mean": combined_mean
            })

    final_combined_df = pd.DataFrame(final_combined_rows)
    final_combined_df.to_csv(os.path.join(workdirectory, "final_combined_means.csv"), index=False)

def plot_combined_results(final_combined_means, save_path):
    sorted_dates = sorted(final_combined_means.keys())
    
    all_values = []
    day_averages = []
    day_positions = []
    position_index = 0  
    gap_between_days = 3  

    plt.figure(figsize=(15, 8))

    all_plot_positions = []  

    for day_index, date in enumerate(sorted_dates):
        hours = sorted(final_combined_means[date].keys())
        values = [final_combined_means[date][hour] for hour in hours]
        
        all_values.extend(values)
        day_average = np.mean(values)
        day_averages.append(day_average)
        
        middle_position = position_index + (len(values) - 1) / 2
        day_positions.append(middle_position)
        
        positions = list(range(position_index, position_index + len(values)))
        plt.bar(positions, values)
        all_plot_positions.extend(positions)
        
        plt.scatter(middle_position, day_average, color='red', s=20, zorder=5)
        plt.plot([position_index - 0.5, position_index + len(values) - 0.5], 
                 [day_average, day_average], color='red', linestyle='--')
        
        position_index += len(values) + gap_between_days
    
    def log_trend(x, a, b):
        return a * np.log(x + 1) + b

    popt, _ = curve_fit(log_trend, np.array(day_positions), np.array(day_averages))
    trend_x = np.linspace(min(day_positions), max(day_positions), 500)
    trend_y = log_trend(trend_x, *popt)
    
    #plt.plot(trend_x, trend_y, color='black', linestyle=(0, (3, 5, 1, 5)), linewidth=2)
    plt.xticks(day_positions, [f"Dag {i + 1}" for i in range(len(day_positions))], rotation=45)
    plt.xlabel('Dagen')
    plt.ylabel('Gemiddelde Waarde')
    plt.title('Experiment 3: Gemiddelde per dag en uur over alle camera\'s')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.ylim(0, 2.5)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# Bestandslocatie
workdirectory = r"C:\1AThesis\sliding window\Experiment3"

# Verwerking
final_means = Activity_calculator(workdirectory)
combined_results = combine_cameras(final_means)
save_to_csv(final_means, combined_results, workdirectory)

# Plot en opslaan
plot_save_path = os.path.join(workdirectory, "Experiment 3_Gemiddelde per dag en uur over alle camera's.2.png")
plot_combined_results(combined_results, plot_save_path)

def save_daily_averages(final_means, workdirectory):
    from collections import defaultdict
    import pandas as pd

    # Verzamel alle waarden per dag over alle camera's heen
    daily_values = defaultdict(list)
    for (date, camera_number), hours in final_means.items():
        for value in hours.values():
            daily_values[date].append(value)

    # Bereken daggemiddelden
    daily_averages = []
    for date, values in daily_values.items():
        if values:
            avg = np.mean(values)
            daily_averages.append({
                "Day": f"Dag {len(daily_averages) + 1}",
                "Daily Average": avg
            })

    # Opslaan naar CSV
    df = pd.DataFrame(daily_averages)
    output_path = os.path.join(workdirectory, "daily_averages.csv")
    df.to_csv(output_path, index=False)
    print(f"✅ 'daily_averages.csv' opgeslagen in: {output_path}")
save_daily_averages(final_means, workdirectory)
