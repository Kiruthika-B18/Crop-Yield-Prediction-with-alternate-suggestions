"""
app.py
Flask web application for crop yield prediction
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Load model and artifacts
print("Loading model and artifacts...")
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoders = joblib.load('encoders.pkl')
    print("✓ Model loaded successfully")
except FileNotFoundError:
    print("ERROR: Model files not found. Please run train_model.py first!")
    exit(1)

# Climate data (mock - auto-fill based on location and month)
CLIMATE_DATA = {
    ('Chennai', 'January'): {'temperature': 24, 'rainfall': 25},
    ('Chennai', 'February'): {'temperature': 26, 'rainfall': 10},
    ('Chennai', 'March'): {'temperature': 29, 'rainfall': 15},
    ('Chennai', 'April'): {'temperature': 32, 'rainfall': 30},
    ('Chennai', 'May'): {'temperature': 35, 'rainfall': 50},
    ('Chennai', 'June'): {'temperature': 33, 'rainfall': 55},
    ('Chennai', 'July'): {'temperature': 32, 'rainfall': 80},
    ('Chennai', 'August'): {'temperature': 31, 'rainfall': 120},
    ('Chennai', 'September'): {'temperature': 30, 'rainfall': 140},
    ('Chennai', 'October'): {'temperature': 29, 'rainfall': 300},
    ('Chennai', 'November'): {'temperature': 26, 'rainfall': 350},
    ('Chennai', 'December'): {'temperature': 24, 'rainfall': 140},
    ('Coimbatore', 'January'): {'temperature': 22, 'rainfall': 15},
    ('Coimbatore', 'February'): {'temperature': 24, 'rainfall': 10},
    ('Coimbatore', 'March'): {'temperature': 27, 'rainfall': 20},
    ('Coimbatore', 'April'): {'temperature': 29, 'rainfall': 40},
    ('Coimbatore', 'May'): {'temperature': 30, 'rainfall': 60},
    ('Coimbatore', 'June'): {'temperature': 28, 'rainfall': 80},
    ('Coimbatore', 'July'): {'temperature': 27, 'rainfall': 100},
    ('Coimbatore', 'August'): {'temperature': 27, 'rainfall': 120},
    ('Coimbatore', 'September'): {'temperature': 26, 'rainfall': 140},
    ('Coimbatore', 'October'): {'temperature': 25, 'rainfall': 200},
    ('Coimbatore', 'November'): {'temperature': 23, 'rainfall': 150},
    ('Coimbatore', 'December'): {'temperature': 22, 'rainfall': 50},
    ('Madurai', 'January'): {'temperature': 24, 'rainfall': 20},
    ('Madurai', 'February'): {'temperature': 26, 'rainfall': 15},
    ('Madurai', 'March'): {'temperature': 29, 'rainfall': 25},
    ('Madurai', 'April'): {'temperature': 32, 'rainfall': 45},
    ('Madurai', 'May'): {'temperature': 34, 'rainfall': 65},
    ('Madurai', 'June'): {'temperature': 33, 'rainfall': 60},
    ('Madurai', 'July'): {'temperature': 32, 'rainfall': 70},
    ('Madurai', 'August'): {'temperature': 32, 'rainfall': 90},
    ('Madurai', 'September'): {'temperature': 31, 'rainfall': 110},
    ('Madurai', 'October'): {'temperature': 29, 'rainfall': 180},
    ('Madurai', 'November'): {'temperature': 26, 'rainfall': 200},
    ('Madurai', 'December'): {'temperature': 24, 'rainfall': 80},
    ('Tiruchirappalli', 'January'): {'temperature': 25, 'rainfall': 25},
    ('Tiruchirappalli', 'February'): {'temperature': 27, 'rainfall': 20},
    ('Tiruchirappalli', 'March'): {'temperature': 30, 'rainfall': 30},
    ('Tiruchirappalli', 'April'): {'temperature': 33, 'rainfall': 50},
    ('Tiruchirappalli', 'May'): {'temperature': 35, 'rainfall': 70},
    ('Tiruchirappalli', 'June'): {'temperature': 33, 'rainfall': 90},
    ('Tiruchirappalli', 'July'): {'temperature': 32, 'rainfall': 110},
    ('Tiruchirappalli', 'August'): {'temperature': 31, 'rainfall': 130},
    ('Tiruchirappalli', 'September'): {'temperature': 30, 'rainfall': 150},
    ('Tiruchirappalli', 'October'): {'temperature': 28, 'rainfall': 220},
    ('Tiruchirappalli', 'November'): {'temperature': 26, 'rainfall': 180},
    ('Tiruchirappalli', 'December'): {'temperature': 24, 'rainfall': 60},
    ('Salem', 'January'): {'temperature': 23, 'rainfall': 30},
    ('Salem', 'February'): {'temperature': 25, 'rainfall': 25},
    ('Salem', 'March'): {'temperature': 28, 'rainfall': 35},
    ('Salem', 'April'): {'temperature': 31, 'rainfall': 55},
    ('Salem', 'May'): {'temperature': 33, 'rainfall': 75},
    ('Salem', 'June'): {'temperature': 31, 'rainfall': 95},
    ('Salem', 'July'): {'temperature': 30, 'rainfall': 115},
    ('Salem', 'August'): {'temperature': 29, 'rainfall': 135},
    ('Salem', 'September'): {'temperature': 28, 'rainfall': 155},
    ('Salem', 'October'): {'temperature': 26, 'rainfall': 240},
    ('Salem', 'November'): {'temperature': 24, 'rainfall': 190},
    ('Salem', 'December'): {'temperature': 22, 'rainfall': 70},
    ('Tirunelveli', 'January'): {'temperature': 26, 'rainfall': 40},
    ('Tirunelveli', 'February'): {'temperature': 28, 'rainfall': 35},
    ('Tirunelveli', 'March'): {'temperature': 31, 'rainfall': 45},
    ('Tirunelveli', 'April'): {'temperature': 34, 'rainfall': 65},
    ('Tirunelveli', 'May'): {'temperature': 36, 'rainfall': 85},
    ('Tirunelveli', 'June'): {'temperature': 34, 'rainfall': 105},
    ('Tirunelveli', 'July'): {'temperature': 33, 'rainfall': 125},
    ('Tirunelveli', 'August'): {'temperature': 32, 'rainfall': 145},
    ('Tirunelveli', 'September'): {'temperature': 31, 'rainfall': 165},
    ('Tirunelveli', 'October'): {'temperature': 29, 'rainfall': 260},
    ('Tirunelveli', 'November'): {'temperature': 27, 'rainfall': 210},
    ('Tirunelveli', 'December'): {'temperature': 25, 'rainfall': 80},
    ('Thanjavur', 'January'): {'temperature': 25, 'rainfall': 35},
    ('Thanjavur', 'February'): {'temperature': 27, 'rainfall': 30},
    ('Thanjavur', 'March'): {'temperature': 30, 'rainfall': 40},
    ('Thanjavur', 'April'): {'temperature': 33, 'rainfall': 60},
    ('Thanjavur', 'May'): {'temperature': 35, 'rainfall': 80},
    ('Thanjavur', 'June'): {'temperature': 33, 'rainfall': 100},
    ('Thanjavur', 'July'): {'temperature': 32, 'rainfall': 120},
    ('Thanjavur', 'August'): {'temperature': 31, 'rainfall': 140},
    ('Thanjavur', 'September'): {'temperature': 30, 'rainfall': 160},
    ('Thanjavur', 'October'): {'temperature': 28, 'rainfall': 280},
    ('Thanjavur', 'November'): {'temperature': 26, 'rainfall': 220},
    ('Thanjavur', 'December'): {'temperature': 24, 'rainfall': 90},
    ('Vellore', 'January'): {'temperature': 24, 'rainfall': 20},
    ('Vellore', 'February'): {'temperature': 26, 'rainfall': 15},
    ('Vellore', 'March'): {'temperature': 29, 'rainfall': 25},
    ('Vellore', 'April'): {'temperature': 32, 'rainfall': 45},
    ('Vellore', 'May'): {'temperature': 34, 'rainfall': 65},
    ('Vellore', 'June'): {'temperature': 32, 'rainfall': 85},
    ('Vellore', 'July'): {'temperature': 31, 'rainfall': 105},
    ('Vellore', 'August'): {'temperature': 30, 'rainfall': 125},
    ('Vellore', 'September'): {'temperature': 29, 'rainfall': 145},
    ('Vellore', 'October'): {'temperature': 27, 'rainfall': 200},
    ('Vellore', 'November'): {'temperature': 25, 'rainfall': 150},
    ('Vellore', 'December'): {'temperature': 23, 'rainfall': 50},
    ('Erode', 'January'): {'temperature': 24, 'rainfall': 25},
    ('Erode', 'February'): {'temperature': 26, 'rainfall': 20},
    ('Erode', 'March'): {'temperature': 29, 'rainfall': 30},
    ('Erode', 'April'): {'temperature': 32, 'rainfall': 50},
    ('Erode', 'May'): {'temperature': 34, 'rainfall': 70},
    ('Erode', 'June'): {'temperature': 32, 'rainfall': 90},
    ('Erode', 'July'): {'temperature': 31, 'rainfall': 110},
    ('Erode', 'August'): {'temperature': 30, 'rainfall': 130},
    ('Erode', 'September'): {'temperature': 29, 'rainfall': 150},
    ('Erode', 'October'): {'temperature': 27, 'rainfall': 220},
    ('Erode', 'November'): {'temperature': 25, 'rainfall': 170},
    ('Erode', 'December'): {'temperature': 23, 'rainfall': 60},
    ('Thoothukudi', 'January'): {'temperature': 27, 'rainfall': 45},
    ('Thoothukudi', 'February'): {'temperature': 29, 'rainfall': 40},
    ('Thoothukudi', 'March'): {'temperature': 32, 'rainfall': 50},
    ('Thoothukudi', 'April'): {'temperature': 35, 'rainfall': 70},
    ('Thoothukudi', 'May'): {'temperature': 37, 'rainfall': 90},
    ('Thoothukudi', 'June'): {'temperature': 35, 'rainfall': 110},
    ('Thoothukudi', 'July'): {'temperature': 34, 'rainfall': 130},
    ('Thoothukudi', 'August'): {'temperature': 33, 'rainfall': 150},
    ('Thoothukudi', 'September'): {'temperature': 32, 'rainfall': 170},
    ('Thoothukudi', 'October'): {'temperature': 30, 'rainfall': 240},
    ('Thoothukudi', 'November'): {'temperature': 28, 'rainfall': 190},
    ('Thoothukudi', 'December'): {'temperature': 26, 'rainfall': 70}
}

# Reference data
DISTRICTS = ['Chennai', 'Coimbatore', 'Madurai', 'Tiruchirappalli', 'Salem', 
             'Tirunelveli', 'Thanjavur', 'Vellore', 'Erode', 'Thoothukudi']

TALUKS = {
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

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June',
          'July', 'August', 'September', 'October', 'November', 'December']

SOIL_TYPES = ['Black Soil', 'Red Soil', 'Alluvial Soil', 'Laterite Soil', 
              'Sandy Soil', 'Clay Soil', 'Loamy Soil']

CROP_TYPES = ['Rice', 'Wheat', 'Maize', 'Sugarcane', 'Cotton', 'Groundnut',
              'Sunflower', 'Banana', 'Turmeric', 'Chilli', 'Tomato', 
              'Onion', 'Potato', 'Safflower', 'Coconut']

# Crop information
CROP_INFO = {
    'Rice': {'duration': 120, 'market_price': 2500},
    'Wheat': {'duration': 110, 'market_price': 2200},
    'Maize': {'duration': 90, 'market_price': 1800},
    'Sugarcane': {'duration': 365, 'market_price': 3200},
    'Cotton': {'duration': 180, 'market_price': 6500},
    'Groundnut': {'duration': 120, 'market_price': 5500},
    'Sunflower': {'duration': 90, 'market_price': 6000},
    'Banana': {'duration': 365, 'market_price': 1200},
    'Turmeric': {'duration': 240, 'market_price': 8000},
    'Chilli': {'duration': 150, 'market_price': 7000},
    'Tomato': {'duration': 90, 'market_price': 1500},
    'Onion': {'duration': 120, 'market_price': 2000},
    'Potato': {'duration': 90, 'market_price': 1800},
    'Safflower': {'duration': 120, 'market_price': 5800},
    'Coconut': {'duration': 365, 'market_price': 3500},
}

# Complete pesticide recommendations for all crops
PESTICIDES = {
    'Rice': {
        'organic': [
            {'name': 'Neem Oil', 'quantity': '2 liters per acre'},
            {'name': 'Trichoderma', 'quantity': '2.5 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Chlorpyrifos', 'quantity': '1 liter per acre'},
            {'name': 'Carbendazim', 'quantity': '500 grams per acre'}
        ]
    },
    'Wheat': {
        'organic': [
            {'name': 'Neem Cake', 'quantity': '100 kg per acre'},
            {'name': 'Garlic Extract', 'quantity': '5 liters per acre'}
        ],
        'inorganic': [
            {'name': 'Mancozeb', 'quantity': '2 kg per acre'},
            {'name': 'Carbendazim', 'quantity': '500 grams per acre'}
        ]
    },
    'Maize': {
        'organic': [
            {'name': 'Neem Oil', 'quantity': '1.5 liters per acre'},
            {'name': 'Trichoderma', 'quantity': '2 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Atrazine', 'quantity': '1 kg per acre'},
            {'name': 'Carbofuran', 'quantity': '10 kg per acre'}
        ]
    },
    'Sugarcane': {
        'organic': [
            {'name': 'Neem Cake', 'quantity': '150 kg per acre'},
            {'name': 'Beauveria bassiana', 'quantity': '2 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Imidacloprid', 'quantity': '250 ml per acre'},
            {'name': 'Chlorantraniliprole', 'quantity': '150 ml per acre'}
        ]
    },
    'Cotton': {
        'organic': [
            {'name': 'Neem Cake', 'quantity': '100 kg per acre'},
            {'name': 'Beauveria bassiana', 'quantity': '1 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Imidacloprid', 'quantity': '200 ml per acre'},
            {'name': 'Profenofos', 'quantity': '1 liter per acre'}
        ]
    },
    'Groundnut': {
        'organic': [
            {'name': 'Neem Oil', 'quantity': '2 liters per acre'},
            {'name': 'Trichoderma', 'quantity': '2 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Chlorpyriphos', 'quantity': '1.5 liters per acre'},
            {'name': 'Carbendazim', 'quantity': '500 grams per acre'}
        ]
    },
    'Sunflower': {
        'organic': [
            {'name': 'Neem Oil', 'quantity': '1.5 liters per acre'},
            {'name': 'Garlic Spray', 'quantity': '3 liters per acre'}
        ],
        'inorganic': [
            {'name': 'Imidacloprid', 'quantity': '150 ml per acre'},
            {'name': 'Carbendazim', 'quantity': '400 grams per acre'}
        ]
    },
    'Banana': {
        'organic': [
            {'name': 'Neem Cake', 'quantity': '200 kg per acre'},
            {'name': 'Pseudomonas fluorescens', 'quantity': '2.5 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Carbofuran', 'quantity': '15 kg per acre'},
            {'name': 'Chlorpyriphos', 'quantity': '2 liters per acre'}
        ]
    },
    'Turmeric': {
        'organic': [
            {'name': 'Neem Oil', 'quantity': '3 liters per acre'},
            {'name': 'Trichoderma', 'quantity': '3 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Mancozeb', 'quantity': '2.5 kg per acre'},
            {'name': 'Carbendazim', 'quantity': '600 grams per acre'}
        ]
    },
    'Chilli': {
        'organic': [
            {'name': 'Neem Oil', 'quantity': '2.5 liters per acre'},
            {'name': 'Garlic-Chilli Extract', 'quantity': '4 liters per acre'}
        ],
        'inorganic': [
            {'name': 'Imidacloprid', 'quantity': '200 ml per acre'},
            {'name': 'Mancozeb', 'quantity': '2 kg per acre'}
        ]
    },
    'Tomato': {
        'organic': [
            {'name': 'Neem Oil', 'quantity': '2 liters per acre'},
            {'name': 'Trichoderma', 'quantity': '2 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Indoxacarb', 'quantity': '300 ml per acre'},
            {'name': 'Mancozeb', 'quantity': '1.5 kg per acre'}
        ]
    },
    'Onion': {
        'organic': [
            {'name': 'Neem Cake', 'quantity': '120 kg per acre'},
            {'name': 'Garlic Extract', 'quantity': '3 liters per acre'}
        ],
        'inorganic': [
            {'name': 'Chlorpyriphos', 'quantity': '1.2 liters per acre'},
            {'name': 'Carbendazim', 'quantity': '500 grams per acre'}
        ]
    },
    'Potato': {
        'organic': [
            {'name': 'Neem Cake', 'quantity': '150 kg per acre'},
            {'name': 'Trichoderma', 'quantity': '2.5 kg per acre'}
        ],
        'inorganic': [
            {'name': 'Imidacloprid', 'quantity': '250 ml per acre'},
            {'name': 'Mancozeb', 'quantity': '2 kg per acre'}
        ]
    },
    'Safflower': {
        'organic': [
            {'name': 'Neem Oil', 'quantity': '1.5 liters per acre'},
            {'name': 'Garlic Spray', 'quantity': '2.5 liters per acre'}
        ],
        'inorganic': [
            {'name': 'Chlorpyriphos', 'quantity': '1 liter per acre'},
            {'name': 'Carbendazim', 'quantity': '400 grams per acre'}
        ]
    },
    'Coconut': {
        'organic': [
            {'name': 'Neem Cake', 'quantity': '5 kg per palm per year'},
            {'name': 'Pseudomonas fluorescens', 'quantity': '50 grams per palm'}
        ],
        'inorganic': [
            {'name': 'Monocrotophos', 'quantity': '10 ml per palm'},
            {'name': 'Carbaryl', 'quantity': '20 grams per palm'}
        ]
    }
}

# Complete multi-cropping recommendations for all crops
MULTI_CROPPING = {
    'Rice': [
        {'crop': 'Azolla', 'compatibility': 'Excellent', 'benefit': 'Nitrogen fixation, reduces fertilizer requirement by 30%'},
        {'crop': 'Fish (Aquaculture)', 'compatibility': 'Good', 'benefit': 'Additional protein source and weed control'}
    ],
    'Wheat': [
        {'crop': 'Chickpea', 'compatibility': 'Excellent', 'benefit': 'Nitrogen fixation, improves soil health'},
        {'crop': 'Mustard', 'compatibility': 'Good', 'benefit': 'Additional oilseed crop income'}
    ],
    'Maize': [
        {'crop': 'Soybean', 'compatibility': 'Excellent', 'benefit': 'Nitrogen fixation, improves yield'},
        {'crop': 'Cowpea', 'compatibility': 'Good', 'benefit': 'Soil enrichment and additional fodder'}
    ],
    'Sugarcane': [
        {'crop': 'Black Gram', 'compatibility': 'Excellent', 'benefit': 'Nitrogen fixation, additional pulse crop'},
        {'crop': 'Onion', 'compatibility': 'Good', 'benefit': 'Intercropping for additional income'}
    ],
    'Cotton': [
        {'crop': 'Green Gram', 'compatibility': 'Excellent', 'benefit': 'Nitrogen fixation, improves soil fertility'},
        {'crop': 'Onion', 'compatibility': 'Good', 'benefit': 'Efficient land use, different harvest times'}
    ],
    'Groundnut': [
        {'crop': 'Pearl Millet', 'compatibility': 'Excellent', 'benefit': 'Efficient space utilization, soil conservation'},
        {'crop': 'Sunflower', 'compatibility': 'Good', 'benefit': 'Additional oilseed crop income'}
    ],
    'Sunflower': [
        {'crop': 'Black Gram', 'compatibility': 'Excellent', 'benefit': 'Nitrogen fixation, improves soil health'},
        {'crop': 'Cowpea', 'compatibility': 'Good', 'benefit': 'Soil enrichment and additional income'}
    ],
    'Banana': [
        {'crop': 'Turmeric', 'compatibility': 'Excellent', 'benefit': 'Shade loving crop, additional income'},
        {'crop': 'Ginger', 'compatibility': 'Good', 'benefit': 'Utilizes same shade conditions'}
    ],
    'Turmeric': [
        {'crop': 'Chilli', 'compatibility': 'Excellent', 'benefit': 'Similar growing conditions, pest control'},
        {'crop': 'Onion', 'compatibility': 'Good', 'benefit': 'Efficient land utilization'}
    ],
    'Chilli': [
        {'crop': 'Onion', 'compatibility': 'Excellent', 'benefit': 'Pest repellent properties'},
        {'crop': 'Coriander', 'compatibility': 'Good', 'benefit': 'Companion planting for pest control'}
    ],
    'Tomato': [
        {'crop': 'Basil', 'compatibility': 'Excellent', 'benefit': 'Natural pest repellent, improves flavor'},
        {'crop': 'Marigold', 'compatibility': 'Good', 'benefit': 'Nematode control and pest repellent'}
    ],
    'Onion': [
        {'crop': 'Carrot', 'compatibility': 'Excellent', 'benefit': 'Companion planting, pest control'},
        {'crop': 'Cabbage', 'compatibility': 'Good', 'benefit': 'Efficient space utilization'}
    ],
    'Potato': [
        {'crop': 'Beans', 'compatibility': 'Excellent', 'benefit': 'Nitrogen fixation, improves soil fertility'},
        {'crop': 'Horseradish', 'compatibility': 'Good', 'benefit': 'Natural pest repellent'}
    ],
    'Safflower': [
        {'crop': 'Chickpea', 'compatibility': 'Excellent', 'benefit': 'Nitrogen fixation, improves yield'},
        {'crop': 'Lentil', 'compatibility': 'Good', 'benefit': 'Additional pulse crop income'}
    ],
    'Coconut': [
        {'crop': 'Black Pepper', 'compatibility': 'Excellent', 'benefit': 'Climber crop, additional spice income'},
        {'crop': 'Cocoa', 'compatibility': 'Good', 'benefit': 'Shade loving crop, additional income'}
    ]
}

# Alternative crop recommendations based on low yield conditions
ALTERNATIVE_CROPS = {
    'Rice': [
        {'crop': 'Maize', 'reason': 'Better suited for current temperature and rainfall conditions'},
        {'crop': 'Pulses', 'reason': 'Lower water requirement and good market price'},
        {'crop': 'Oilseeds', 'reason': 'Adaptable to varying climate conditions'}
    ],
    'Wheat': [
        {'crop': 'Barley', 'reason': 'More tolerant to temperature fluctuations'},
        {'crop': 'Chickpea', 'reason': 'Better suited for soil conditions'},
        {'crop': 'Mustard', 'reason': 'Good alternative with stable yield'}
    ],
    'Maize': [
        {'crop': 'Sorghum', 'reason': 'More drought resistant'},
        {'crop': 'Pearl Millet', 'reason': 'Better for low rainfall conditions'},
        {'crop': 'Pulses', 'reason': 'Improves soil health'}
    ],
    'Sugarcane': [
        {'crop': 'Turmeric', 'reason': 'Similar duration but better returns'},
        {'crop': 'Banana', 'reason': 'Better suited for current climate'},
        {'crop': 'Cotton', 'reason': 'Lower water requirement'}
    ],
    'Cotton': [
        {'crop': 'Groundnut', 'reason': 'Better soil utilization'},
        {'crop': 'Soybean', 'reason': 'More climate resilient'},
        {'crop': 'Sunflower', 'reason': 'Shorter duration with good returns'}
    ],
    'Groundnut': [
        {'crop': 'Sesame', 'reason': 'More drought tolerant'},
        {'crop': 'Sunflower', 'reason': 'Better market price'},
        {'crop': 'Pulses', 'reason': 'Improves soil nitrogen'}
    ],
    'Sunflower': [
        {'crop': 'Safflower', 'reason': 'More suitable for current conditions'},
        {'crop': 'Groundnut', 'reason': 'Better yield potential'},
        {'crop': 'Soybean', 'reason': 'Good alternative oilseed'}
    ],
    'Banana': [
        {'crop': 'Papaya', 'reason': 'Shorter duration with quick returns'},
        {'crop': 'Pineapple', 'reason': 'Better suited for soil type'},
        {'crop': 'Turmeric', 'reason': 'High value alternative'}
    ],
    'Turmeric': [
        {'crop': 'Ginger', 'reason': 'Similar growing conditions'},
        {'crop': 'Chilli', 'reason': 'Better market dynamics'},
        {'crop': 'Onion', 'reason': 'Shorter duration crop'}
    ],
    'Chilli': [
        {'crop': 'Tomato', 'reason': 'Similar cultivation practices'},
        {'crop': 'Brinjal', 'reason': 'More climate resilient'},
        {'crop': 'Capsicum', 'reason': 'Higher value alternative'}
    ],
    'Tomato': [
        {'crop': 'Cucumber', 'reason': 'Better yield in current conditions'},
        {'crop': 'Okra', 'reason': 'More pest resistant'},
        {'crop': 'Beans', 'reason': 'Shorter duration with stable returns'}
    ],
    'Onion': [
        {'crop': 'Garlic', 'reason': 'Similar cultivation requirements'},
        {'crop': 'Potato', 'reason': 'Better suited for soil type'},
        {'crop': 'Carrot', 'reason': 'Good alternative root vegetable'}
    ],
    'Potato': [
        {'crop': 'Sweet Potato', 'reason': 'More climate adaptable'},
        {'crop': 'Tapioca', 'reason': 'Better for current conditions'},
        {'crop': 'Onion', 'reason': 'Good market alternative'}
    ],
    'Safflower': [
        {'crop': 'Sunflower', 'reason': 'Better oil content and yield'},
        {'crop': 'Groundnut', 'reason': 'More stable returns'},
        {'crop': 'Sesame', 'reason': 'Drought resistant alternative'}
    ],
    'Coconut': [
        {'crop': 'Arecanut', 'reason': 'Similar perennial crop'},
        {'crop': 'Cashew', 'reason': 'Better for current soil conditions'},
        {'crop': 'Mango', 'reason': 'Good long-term alternative'}
    ]
}

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    """Prediction form page"""
    return render_template('predict.html', 
                         districts=DISTRICTS,
                         months=MONTHS,
                         soil_types=SOIL_TYPES,
                         crop_types=CROP_TYPES)

@app.route('/api/taluks/<district>')
def get_taluks(district):
    """API endpoint to get taluks for a district"""
    return jsonify(TALUKS.get(district, []))

@app.route('/api/climate/<district>/<month>')
def get_climate(district, month):
    """API endpoint to get climate data"""
    key = (district, month)
    if key in CLIMATE_DATA:
        return jsonify(CLIMATE_DATA[key])
    # Default values if not found
    return jsonify({'temperature': 28, 'rainfall': 100})

def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, (np.integer)):
        return int(obj)
    elif isinstance(obj, (np.floating)):
        return float(obj)
    elif isinstance(obj, (np.bool_)):
        return bool(obj)
    elif isinstance(obj, (np.ndarray)):
        return obj.tolist()
    elif isinstance(obj, (dict)):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for prediction"""
    try:
        data = request.json
        print("Received data:", data)
        
        # Prepare input data
        input_data = {
            'district': str(data['district']),
            'taluk': str(data['taluk']),
            'month': str(data['month']),
            'year': int(data['year']),
            'temperature': float(data['temperature']),
            'rainfall': float(data['rainfall']),
            'soil_type': str(data['soilType']),
            'crop_type': str(data['cropType']),
            'land_area': float(data['landArea'])
        }
        
        print("Processed input data:", input_data)
        
        # Encode categorical variables
        encoded_data = input_data.copy()
        for col in ['district', 'taluk', 'month', 'soil_type', 'crop_type']:
            try:
                encoded_value = encoders[col].transform([input_data[col]])[0]
                encoded_data[col] = int(encoded_value)  # Convert to Python int
            except ValueError:
                # Handle unknown categories
                encoded_data[col] = 0
        
        print("Encoded data:", encoded_data)
        
        # Prepare feature vector
        feature_vector = [[
            encoded_data['district'],
            encoded_data['taluk'],
            encoded_data['month'],
            encoded_data['year'],
            encoded_data['temperature'],
            encoded_data['rainfall'],
            encoded_data['soil_type'],
            encoded_data['crop_type'],
            encoded_data['land_area']
        ]]
        
        # Scale features
        feature_vector_scaled = scaler.transform(feature_vector)
        
        # Make prediction
        yield_pred = model.predict(feature_vector_scaled)[0]
        yield_per_hectare = max(0, float(round(yield_pred, 2)))  # Convert to Python float
        
        print(f"Predicted yield: {yield_per_hectare}")
        
        # Get crop information
        crop_info = CROP_INFO.get(data['cropType'], {'duration': 120, 'market_price': 2500})
        
        # Determine irrigation type based on crop and rainfall
        rainfall = float(data['rainfall'])
        crop_type = data['cropType']
        
        # Crop-specific irrigation recommendations
        if crop_type == 'Coconut':
            # Coconut needs consistent moisture but not waterlogging
            if rainfall < 100:
                irrigation = 'Drip Irrigation (Recommended for water conservation in coconut)'
            elif rainfall < 200:
                irrigation = 'Basin Irrigation (Moderate water requirement for coconut)'
            else:
                irrigation = 'Rainfed with proper drainage (Coconut prefers well-drained soil)'
        elif crop_type in ['Rice', 'Sugarcane']:
            # Water-intensive crops
            if rainfall < 150:
                irrigation = 'Flood Irrigation (Required for water-intensive crops)'
            elif rainfall < 300:
                irrigation = 'Furrow Irrigation (Moderate water supply)'
            else:
                irrigation = 'Surface Irrigation (Sufficient rainfall available)'
        elif crop_type in ['Banana', 'Turmeric']:
            # Moderate water requirement crops
            if rainfall < 100:
                irrigation = 'Drip Irrigation (Efficient water use for high-value crops)'
            elif rainfall < 200:
                irrigation = 'Sprinkler Irrigation (Moderate water requirement)'
            else:
                irrigation = 'Surface Irrigation (Adequate rainfall)'
        else:
            # General crops
            if rainfall < 100:
                irrigation = 'Drip Irrigation (Recommended for water conservation)'
            elif rainfall < 200:
                irrigation = 'Sprinkler Irrigation (Moderate water requirement)'
            else:
                irrigation = 'Surface Irrigation / Rainfed (Sufficient rainfall)'
        
        # Get pesticides with fallback
        pesticides = PESTICIDES.get(data['cropType'], {
            'organic': [
                {'name': 'Neem Oil', 'quantity': '2 liters per acre'},
                {'name': 'Biocontrol agents', 'quantity': '1 kg per acre'}
            ],
            'inorganic': [
                {'name': 'General pesticide', 'quantity': '500 ml per acre'},
                {'name': 'Fungicide', 'quantity': '300 grams per acre'}
            ]
        })
        
        # Yield analysis
        base_yield = CROP_INFO.get(data['cropType'], {}).get('market_price', 3000) * 2
        is_low = bool(yield_per_hectare < base_yield * 0.7)  # Convert to Python bool
        reasons = []
        if is_low:
            if float(data['temperature']) < 20:
                reasons.append('Temperature is too low for optimal growth')
            elif float(data['temperature']) > 35:
                reasons.append('Temperature is too high for optimal growth')
            if rainfall < 50:
                reasons.append('Insufficient rainfall - implement irrigation')
            if not reasons:
                reasons.append('Consider soil amendment and proper nutrient management')
        
        # Multi-cropping with fallback
        multi_cropping = MULTI_CROPPING.get(data['cropType'], [
            {'crop': 'Legumes', 'compatibility': 'Good', 'benefit': 'Nitrogen fixation, soil health improvement'}
        ])
        
        # Alternative crops suggestion
        
                # Alternative crops suggestion - Return only ONE best alternative
        alternative_crops = []
        if is_low:
            all_alternatives = ALTERNATIVE_CROPS.get(data['cropType'], [
                {'crop': 'Pulses', 'reason': 'Good for soil health and stable yield'},
                {'crop': 'Oilseeds', 'reason': 'Better adapted to current conditions'},
                {'crop': 'Cereals', 'reason': 'More climate resilient'}
            ])
            # Return only the first (best) alternative
            alternative_crops = [all_alternatives[0]] if all_alternatives else []

        # Build result with explicit type conversion
        result = {
            'yieldPerHectare': float(yield_per_hectare),
            'duration': int(crop_info['duration']),
            'marketPrice': int(crop_info['market_price']),
            'irrigationType': str(irrigation),
            'pesticides': {
                'organic': [{'name': str(p['name']), 'quantity': str(p['quantity'])} for p in pesticides['organic']],
                'inorganic': [{'name': str(p['name']), 'quantity': str(p['quantity'])} for p in pesticides['inorganic']]
            },
            'yieldAnalysis': {
                'isLow': bool(is_low),
                'reasons': [str(reason) for reason in reasons]
            },
            'multiCroppingRecommendations': [
                {
                    'crop': str(rec['crop']),
                    'compatibility': str(rec['compatibility']),
                    'benefit': str(rec['benefit'])
                } for rec in multi_cropping
            ],
            'alternativeCrops': [
                {
                    'crop': str(alt_crop['crop']),
                    'reason': str(alt_crop['reason'])
                } for alt_crop in alternative_crops
            ]
        }
        
        # Convert all numpy types to Python native types
        result = convert_to_serializable(result)
        
        print("Final result:", result)
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

@app.route('/api/alternative_predict', methods=['POST'])
def alternative_predict():
    """API endpoint for alternative crop prediction"""
    try:
        data = request.json
        print("Alternative crop prediction data:", data)
        
        # Prepare input data for alternative crop
        input_data = {
            'district': str(data['district']),
            'taluk': str(data['taluk']),
            'month': str(data['month']),
            'year': int(data['year']),
            'temperature': float(data['temperature']),
            'rainfall': float(data['rainfall']),
            'soil_type': str(data['soilType']),
            'crop_type': str(data['cropType']),  # This is the alternative crop
            'land_area': float(data['landArea'])
        }
        
        # Encode categorical variables
        encoded_data = input_data.copy()
        for col in ['district', 'taluk', 'month', 'soil_type', 'crop_type']:
            try:
                encoded_value = encoders[col].transform([input_data[col]])[0]
                encoded_data[col] = int(encoded_value)
            except ValueError:
                encoded_data[col] = 0
        
        # Prepare feature vector
        feature_vector = [[
            encoded_data['district'],
            encoded_data['taluk'],
            encoded_data['month'],
            encoded_data['year'],
            encoded_data['temperature'],
            encoded_data['rainfall'],
            encoded_data['soil_type'],
            encoded_data['crop_type'],
            encoded_data['land_area']
        ]]
        
        # Scale features and predict
        feature_vector_scaled = scaler.transform(feature_vector)
        yield_pred = model.predict(feature_vector_scaled)[0]
        yield_per_hectare = max(0, float(round(yield_pred, 2)))
        
        # Get crop information for alternative crop
        crop_info = CROP_INFO.get(data['cropType'], {'duration': 120, 'market_price': 2500})
        
        # Get pesticides for alternative crop
        pesticides = PESTICIDES.get(data['cropType'], {
            'organic': [
                {'name': 'Neem Oil', 'quantity': '2 liters per acre'},
                {'name': 'Biocontrol agents', 'quantity': '1 kg per acre'}
            ],
            'inorganic': [
                {'name': 'General pesticide', 'quantity': '500 ml per acre'},
                {'name': 'Fungicide', 'quantity': '300 grams per acre'}
            ]
        })
        
        # Multi-cropping for alternative crop
        multi_cropping = MULTI_CROPPING.get(data['cropType'], [
            {'crop': 'Legumes', 'compatibility': 'Good', 'benefit': 'Nitrogen fixation, soil health improvement'}
        ])
        
        # Determine irrigation for alternative crop
        rainfall = float(data['rainfall'])
        crop_type = data['cropType']
        
        if crop_type == 'Coconut':
            if rainfall < 100:
                irrigation = 'Drip Irrigation (Recommended for water conservation)'
            elif rainfall < 200:
                irrigation = 'Basin Irrigation (Moderate water requirement)'
            else:
                irrigation = 'Rainfed with proper drainage'
        else:
            if rainfall < 100:
                irrigation = 'Drip Irrigation (Recommended for water conservation)'
            elif rainfall < 200:
                irrigation = 'Sprinkler Irrigation (Moderate water requirement)'
            else:
                irrigation = 'Surface Irrigation / Rainfed (Sufficient rainfall)'
        
        result = {
            'cropType': str(data['cropType']),
            'yieldPerHectare': float(yield_per_hectare),
            'duration': int(crop_info['duration']),
            'marketPrice': int(crop_info['market_price']),
            'irrigationType': str(irrigation),
            'pesticides': {
                'organic': [{'name': str(p['name']), 'quantity': str(p['quantity'])} for p in pesticides['organic']],
                'inorganic': [{'name': str(p['name']), 'quantity': str(p['quantity'])} for p in pesticides['inorganic']]
            },
            'multiCroppingRecommendations': [
                {
                    'crop': str(rec['crop']),
                    'compatibility': str(rec['compatibility']),
                    'benefit': str(rec['benefit'])
                } for rec in multi_cropping
            ]
        }
        
        result = convert_to_serializable(result)
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in alternative prediction: {str(e)}")
        return jsonify({'error': str(e)}), 400

@app.route('/results')
def results_page():
    """Results page"""
    return render_template('results.html')

@app.route('/alternative_results')
def alternative_results_page():
    """Alternative crops results page"""
    return render_template('alternative_results.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)