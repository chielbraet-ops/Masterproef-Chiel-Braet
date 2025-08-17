# -*- coding: utf-8 -*-
"""
Created on Fri Mar 21 11:25:30 2025

@author: chiel
"""

import os
import numpy as np
from collections import defaultdict

def Activity_calculator(folder_path):
    # Controleer of de directory bestaat
    if not os.path.exists(folder_path):
        print(f"Error: Directory '{folder_path}' does not exist!")
        return []

    # Haal alle bestanden op in de map
    files_list = [file for file in os.listdir(folder_path) if file.endswith("_mean.npy")]
    files_list.sort()  # Sorteer de bestanden alfabetisch

    # Dictionary om resultaten per (dag, camera, uur) op te slaan
    day_camera_dict = defaultdict(lambda: defaultdict(list))
    
    for i, file in enumerate(files_list):
        file_path = os.path.join(folder_path, file)
        
        try:
            # Controleer of het bestand een pickle-bestand is
            if file.endswith(".pkl"):
                data = np.load(file_path, allow_pickle=True)
            else:
                data = np.load(file_path, allow_pickle=False)
                
            mean = np.mean(data)
            
            # Bestandsnaam splitsen: Camera, Datum en Starttijd (bv. 'D68VOGH31.20240415_131026_mean.npy')
            file_parts = file.split("_")
            day_camera = file_parts[0]  # 'D68VOGH31.20240415'
            camera_number = day_camera.split("VOGH")[1][:2]  # Haalt bijvoorbeeld '31' uit 'VOGH31'
            date = day_camera.split(".")[1]  # '20240415'
            start_time = file_parts[1]  # '131026'
            hour = start_time[:2]  # '13'
            
            # Bepaal de eindtijd van de huidige video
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

            #normaal= Als de volgende video een andere camera of andere dag is, zet de eindtijd op het einde van het uur
            if next_camera_number != camera_number or next_date != date:
                next_start_time = f"{str(int(hour) + 1).zfill(2)}0000"

            # Bereken duur van deze file in seconden
            start_dt = int(start_time[:2]) * 3600 + int(start_time[2:4]) * 60 + int(start_time[4:6])
            next_start_dt = int(next_start_time[:2]) * 3600 + int(next_start_time[2:4]) * 60 + int(next_start_time[4:6])
            duration = next_start_dt - start_dt

            # Voeg het gemiddelde en de duur toe aan de juiste dag-camera-uur lijst
            day_camera_dict[(date, camera_number)][hour].append((mean, duration))
        
        except Exception as e:
            print(f"Error loading {file}: {e}")
    
    # Bereken het gewogen gemiddelde per dag-camera-uur
    final_means = {}
    for (date, camera_number), hours in day_camera_dict.items():
        final_means[(date, camera_number)] = {}
        for hour, values in hours.items():
            total_weight = sum([duration for mean, duration in values])
            if total_weight > 0:
                weighted_mean = sum([mean * (duration / total_weight) for mean, duration in values])
                final_means[(date, camera_number)][hour] = weighted_mean

    # Print resultaten
    for (date, camera_number), hour_data in final_means.items():
        print(f"\nResults for Date: {date}, Camera: {camera_number}")
        for hour, weighted_mean in hour_data.items():
            print(f"  Hour {hour}: Weighted Mean: {weighted_mean}")

    return final_means
    
# Gebruik de functie
final_means=Activity_calculator("C:/1AThesis/sliding window/Experiment2/")

#waaden van alle camera's bij elkaar tellen en gemiddelde nemen
from collections import defaultdict

def combine_cameras(final_means):
    # Dictionary om gecombineerde resultaten per dag en uur op te slaan
    combined_results = defaultdict(dict)

    for (date, camera_number), hour_data in final_means.items():
        for hour, mean_value in hour_data.items():
            
            # Als het uur nog niet bestaat in de gecombineerde dict, maak een lege lijst aan
            if hour not in combined_results[date]:
                combined_results[date][hour] = []
            
            # Voeg de gevonden waarde toe aan de lijst voor dat uur
            combined_results[date][hour].append(mean_value)
    
    # Gemiddelde berekening voor elk uur per dag over alle camera's
    final_combined_means = {}
    
    for date, hour_data in combined_results.items():
        final_combined_means[date] = {}
        for hour, values in hour_data.items():
            # Bereken het gemiddelde van de waarden van de 4 camera's
            final_combined_means[date][hour] = np.mean(values)
    
    # Print resultaten
    for date, hours in final_combined_means.items():
        print(f"\nResults for Date: {date}")
        for hour, average_value in hours.items():
            print(f"  Hour {hour}: Combined Average: {average_value}")
    
    return final_combined_means

# Gebruik de functie met jouw 'final_means' variabele
combined_results = combine_cameras(final_means)

#csv maken 
import pandas as pd
import os

def save_to_csv(final_means, final_combined_means, workdirectory):
    # Controleer of de directory bestaat
    if not os.path.exists(workdirectory):
        os.makedirs(workdirectory)
    
    # 📌 Opslaan van 'final_means'
    final_means_rows = []
    for (date, camera_number), hours in final_means.items():
        for hour, weighted_mean in hours.items():
            final_means_rows.append({
                "Date": date,
                "Camera": camera_number,
                "Hour": hour,
                "Weighted Mean": weighted_mean
            })

    # Maak DataFrame van 'final_means' en exporteer
    final_means_df = pd.DataFrame(final_means_rows)
    final_means_df = final_means_df[["Date", "Camera", "Hour", "Weighted Mean"]]
    final_means_path = os.path.join(workdirectory, "final_means.csv")
    final_means_df.to_csv(final_means_path, index=False)
    print(f"✅ 'final_means' CSV-bestand succesvol opgeslagen als '{final_means_path}'")
    
    # 📌 Opslaan van 'final_combined_means'
    final_combined_rows = []
    for date, hours in final_combined_means.items():
        for hour, combined_mean in hours.items():
            final_combined_rows.append({
                "Date": date,
                "Hour": hour,
                "Combined Mean": combined_mean
            })

    # Maak DataFrame van 'final_combined_means' en exporteer
    final_combined_df = pd.DataFrame(final_combined_rows)
    final_combined_df = final_combined_df[["Date", "Hour", "Combined Mean"]]
    final_combined_path = os.path.join(workdirectory, "final_combined_means.csv")
    final_combined_df.to_csv(final_combined_path, index=False)
    print(f"✅ 'final_combined_means' CSV-bestand succesvol opgeslagen als '{final_combined_path}'")

# Gebruik de functie met jouw workdirectory
workdirectory = r"C:\1AThesis\sliding window\Experiment2"
save_to_csv(final_means, combined_results, workdirectory)








#bar chart maken
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

def plot_combined_results(final_combined_means):
    # Om data netjes te ordenen
    sorted_dates = sorted(final_combined_means.keys())
    
    # Lijsten voor plotting
    all_values = []
    day_averages = []
    day_positions = []
    all_dates = []
    
    position_index = 0  # Voor de x-as posities van de balken
    gap_between_days = 3  # Hoeveel ruimte tussen dagen

    plt.figure(figsize=(15, 8))  # Stel de figuurgrootte in

    all_plot_positions = []  # Posities van de staven voor het berekenen van de trendlijn

    for day_index, date in enumerate(sorted_dates):
        hours = sorted(final_combined_means[date].keys())
        values = [final_combined_means[date][hour] for hour in hours]
        
        # Opslaan voor de plotting
        all_values.extend(values)
        all_dates.extend([f"Dag {day_index + 1}"] * len(values))  # Enkel dagnummers tonen
        
        # Bereken het gemiddelde voor deze dag
        day_average = np.mean(values)
        day_averages.append(day_average)
        
        # Bereken de x-positie van de dag gemiddelde punt
        middle_position = position_index + (len(values) - 1) / 2
        day_positions.append(middle_position)
        
        # Plot de dagbalken
        positions = list(range(position_index, position_index + len(values)))
        plt.bar(positions, values)
        
        # Voeg data toe voor trendlijn berekening
        all_plot_positions.extend(positions)
        
        # Plot het punt voor de gemiddelde waarde van de dag
        plt.scatter(middle_position, day_average, color='red', s=20, zorder=5)  # Kleinere punt
        
        # Plot de dag gemiddelde lijn (rode stippellijn)
        plt.plot([position_index - 0.5, position_index + len(values) - 0.5], 
                 [day_average, day_average], color='red', linestyle='--')
        
        # Beweeg de index verder, met een beetje ruimte ertussen
        position_index += len(values) + gap_between_days
    
    # Logaritmische trendlijn functie
    def log_trend(x, a, b):
        return a * np.log(x + 1) + b

    # Bepaal trendlijn op basis van de gemiddelde punten
    popt, _ = curve_fit(log_trend, np.array(day_positions), np.array(day_averages))
    trend_x = np.linspace(min(day_positions), max(day_positions), 500)
    trend_y = log_trend(trend_x, *popt)
    
    # Plot de logaritmische trendlijn als stippel-bolletje-stippel lijn
    #plt.plot(trend_x, trend_y, color='black', linestyle=(0, (3, 5, 1, 5)), linewidth=2)

    # Aangepaste X-as (Enkel dagen tonen)
    plt.xticks(day_positions, [f"Dag {i + 1}" for i in range(len(day_positions))], rotation=45)
    
    plt.xlabel('Dagen')
    plt.ylabel('Gemiddelde Waarde')
    plt.title('Experiment 2: Gemiddelde per dag en uur over alle camera\'s')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()  # Layout netjes houden
    
    save_location = r"C:\1AThesis\sliding window\Experiment2"
    file_name = "Experiment 2_Gemiddelde per dag en uur over alle camera's.2.png"
    save_path = os.path.join(save_location, file_name)
    
    # 📌 Plot opslaan als afbeelding
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Toon de plot
    plt.show()

# Gebruik de functie met jouw 'combined_results' variabele
plot_combined_results(combined_results)

def save_daily_averages(final_combined_means, workdirectory):
    import pandas as pd

    # Sorteer de datums voor consistente dagnummers
    sorted_dates = sorted(final_combined_means.keys())
    
    daily_rows = []
    for i, date in enumerate(sorted_dates):
        values = list(final_combined_means[date].values())
        if values:
            daily_avg = np.mean(values)
            daily_rows.append({
                "Day": f"Dag {i + 1}",
                "Daily Average": daily_avg
            })

    # Maak dataframe en sla op als CSV
    df = pd.DataFrame(daily_rows)
    output_path = os.path.join(workdirectory, "daily_averagesss.csv")
    df.to_csv(output_path, index=False)
    print(f"✅ 'daily_averagesss.csv' opgeslagen in: {output_path}")
save_daily_averages(combined_results, workdirectory)







