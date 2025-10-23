"""
generate_dataset.py
Generates synthetic crop yield dataset for training
"""

import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

# Configuration
NUM_SAMPLES = 10000

# Define options
districts = ['Chennai', 'Coimbatore', 'Madurai', 'Tiruchirappalli', 'Salem', 
             'Tirunelveli', 'Thanjavur', 'Vellore', 'Erode', 'Thoothukudi']

taluks = {
    'Chennai': ['Egmore', 'Mylapore', 'Tondiarpet', 'Perambur'],
    'Coimbatore': ['Coimbatore North', 'Coimbatore South', 'Pollachi', 'Mettupalayam'],
    'Madurai': ['Madurai North', 'Madurai South', 'Melur', 'Tirumangalam'],
    'Tiruchirappalli': ['Srirangam', 'Lalgudi', 'Musiri', 'Manapparai'],
    'Salem': ['Salem', 'Attur', 'Mettur', 'Omalur'],
    'Tirunelveli': ['Tirunelveli', 'Ambasamudram', 'Palayamkottai', 'Sankarankovil'],
    'Thanjavur': ['Thanjavur', 'Kumbakonam', 'Pattukkottai', 'Papanasam'],
    'Vellore': ['Vellore', 'Katpadi', 'Gudiyatham', 'Vaniyambadi'],
    'Erode': ['Erode', 'Gobichettipalayam', 'Bhavani', 'Perundurai'],
    'Thoothukudi': ['Thoothukudi', 'Kovilpatti', 'Vilathikulam', 'Ottapidaram']
}

months = ['January', 'February', 'March', 'April', 'May', 'June',
          'July', 'August', 'September', 'October', 'November', 'December']

soil_types = ['Black Soil', 'Red Soil', 'Alluvial Soil', 'Laterite Soil', 
              'Sandy Soil', 'Clay Soil', 'Loamy Soil']

crop_types = ['Rice', 'Wheat', 'Maize', 'Sugarcane', 'Cotton', 'Groundnut',
              'Sunflower', 'Banana', 'Turmeric', 'Chilli', 'Tomato', 
              'Onion', 'Potato', 'Safflower', 'Coconut']

# Base yields per hectare (kg)
base_yields = {
    'Rice': 5000, 'Wheat': 4000, 'Maize': 6000, 'Sugarcane': 80000,
    'Cotton': 1500, 'Groundnut': 2000, 'Sunflower': 1800, 'Banana': 40000,
    'Turmeric': 6000, 'Chilli': 3000, 'Tomato': 35000, 'Onion': 25000,
    'Potato': 30000, 'Safflower': 1200, 'Coconut': 15000
}

# Generate data
data = []

for _ in range(NUM_SAMPLES):
    district = np.random.choice(districts)
    taluk = np.random.choice(taluks[district])
    month = np.random.choice(months)
    year = np.random.randint(2020, 2025)
    
    # Temperature varies by season
    if month in ['December', 'January', 'February']:
        temperature = np.random.uniform(20, 28)
    elif month in ['March', 'April', 'May']:
        temperature = np.random.uniform(28, 38)
    elif month in ['June', 'July', 'August', 'September']:
        temperature = np.random.uniform(25, 32)
    else:
        temperature = np.random.uniform(24, 30)
    
    # Rainfall varies by season
    if month in ['June', 'July', 'August', 'September', 'October', 'November']:
        rainfall = np.random.uniform(100, 300)
    elif month in ['December', 'January']:
        rainfall = np.random.uniform(50, 150)
    else:
        rainfall = np.random.uniform(10, 80)
    
    soil_type = np.random.choice(soil_types)
    land_area = np.random.uniform(0.5, 50)  # hectares
    crop_type = np.random.choice(crop_types)
    
    # Calculate yield with factors
    base_yield = base_yields[crop_type]
    
    # Soil compatibility factor
    soil_factor = 1.0
    soil_compatibility = {
        'Black Soil': ['Cotton', 'Sugarcane', 'Wheat'],
        'Red Soil': ['Groundnut', 'Cotton', 'Maize'],
        'Alluvial Soil': ['Rice', 'Wheat', 'Sugarcane'],
        'Laterite Soil': ['Coconut'],
        'Sandy Soil': ['Groundnut'],
        'Clay Soil': ['Rice', 'Wheat'],
        'Loamy Soil': ['Tomato', 'Potato', 'Onion']
    }
    if crop_type in soil_compatibility.get(soil_type, []):
        soil_factor = np.random.uniform(1.1, 1.2)
    else:
        soil_factor = np.random.uniform(0.85, 0.95)
    
    # Climate factor
    climate_factor = 1.0
    optimal_temps = {
        'Rice': (20, 35), 'Wheat': (15, 25), 'Cotton': (21, 30),
        'Sugarcane': (20, 35), 'Maize': (18, 32)
    }
    optimal_rain = {
        'Rice': (100, 300), 'Wheat': (50, 100), 'Cotton': (50, 150),
        'Sugarcane': (150, 300), 'Maize': (60, 150)
    }
    
    if crop_type in optimal_temps:
        temp_range = optimal_temps[crop_type]
        if temperature < temp_range[0] or temperature > temp_range[1]:
            climate_factor *= 0.85
    
    if crop_type in optimal_rain:
        rain_range = optimal_rain[crop_type]
        if rainfall < rain_range[0]:
            climate_factor *= 0.8
        elif rainfall > rain_range[1]:
            climate_factor *= 0.9
    
    # Add random variation
    random_factor = np.random.uniform(0.9, 1.1)
    
    # Calculate final yield
    yield_per_hectare = base_yield * soil_factor * climate_factor * random_factor
    
    data.append({
        'district': district,
        'taluk': taluk,
        'month': month,
        'year': year,
        'temperature': round(temperature, 2),
        'rainfall': round(rainfall, 2),
        'soil_type': soil_type,
        'land_area': round(land_area, 2),
        'crop_type': crop_type,
        'yield_per_hectare': round(yield_per_hectare, 2)
    })

# Create DataFrame
df = pd.DataFrame(data)

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# Save to CSV
df.to_csv('data/crop_data.csv', index=False)

print(f"✓ Dataset generated successfully!")
print(f"✓ Total samples: {len(df)}")
print(f"✓ File saved to: data/crop_data.csv")
print(f"\nDataset preview:")
print(df.head())
print(f"\nDataset statistics:")
print(df.describe())