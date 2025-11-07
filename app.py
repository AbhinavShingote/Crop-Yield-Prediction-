from flask import Flask, render_template, request
import pickle
import os
import numpy as np

app = Flask(__name__)

# Load the trained model and encoders
model_path = os.path.join('model', 'model.pkl')

if os.path.exists(model_path):
    with open(model_path, 'rb') as file:
        model_data = pickle.load(file)
    
    model = model_data['model']
    le_district = model_data['le_district']
    le_soil = model_data['le_soil']
    le_crop = model_data['le_crop']
    districts = model_data['districts']
    soil_types = model_data['soil_types']
    crops = model_data['crops']
else:
    print("Model file not found. Please run train_model.py first.")
    model, le_district, le_soil, le_crop = None, None, None, None
    districts = []
    soil_types = []
    crops = []

# Crop yield and investment data (in quintal per hectare and rupees per hectare)
crop_data = {
    'Rice': {
        'min_yield': 35, 'max_yield': 50, 'avg_yield': 42,
        'investment': 45000, 'selling_price': 2000  # per quintal
    },
    'Wheat': {
        'min_yield': 30, 'max_yield': 45, 'avg_yield': 38,
        'investment': 35000, 'selling_price': 2200
    },
    'Cotton': {
        'min_yield': 15, 'max_yield': 25, 'avg_yield': 20,
        'investment': 60000, 'selling_price': 6000
    },
    'Sugarcane': {
        'min_yield': 700, 'max_yield': 900, 'avg_yield': 800,
        'investment': 80000, 'selling_price': 320
    },
    'Jowar': {
        'min_yield': 15, 'max_yield': 25, 'avg_yield': 20,
        'investment': 25000, 'selling_price': 2300
    },
    'Bajra': {
        'min_yield': 18, 'max_yield': 28, 'avg_yield': 23,
        'investment': 20000, 'selling_price': 2200
    },
    'Soybean': {
        'min_yield': 15, 'max_yield': 25, 'avg_yield': 20,
        'investment': 32000, 'selling_price': 4000
    },
    'Tur Dal': {
        'min_yield': 10, 'max_yield': 20, 'avg_yield': 15,
        'investment': 30000, 'selling_price': 7000
    },
    'Grapes': {
        'min_yield': 180, 'max_yield': 250, 'avg_yield': 220,
        'investment': 250000, 'selling_price': 5000
    },
    'Onion': {
        'min_yield': 200, 'max_yield': 300, 'avg_yield': 250,
        'investment': 100000, 'selling_price': 1500
    },
    'Tomato': {
        'min_yield': 250, 'max_yield': 350, 'avg_yield': 300,
        'investment': 120000, 'selling_price': 1200
    },
    'Pomegranate': {
        'min_yield': 150, 'max_yield': 200, 'avg_yield': 175,
        'investment': 180000, 'selling_price': 8000
    },
    'Maize': {
        'min_yield': 30, 'max_yield': 45, 'avg_yield': 38,
        'investment': 40000, 'selling_price': 1800
    },
    'Vegetables': {
        'min_yield': 150, 'max_yield': 250, 'avg_yield': 200,
        'investment': 80000, 'selling_price': 2000
    },
    'Coconut': {
        'min_yield': 8000, 'max_yield': 12000, 'avg_yield': 10000,  # nuts per hectare
        'investment': 120000, 'selling_price': 25  # per nut
    },
    'Mango': {
        'min_yield': 80, 'max_yield': 120, 'avg_yield': 100,
        'investment': 150000, 'selling_price': 6000
    },
    'Cashew': {
        'min_yield': 8, 'max_yield': 15, 'avg_yield': 12,
        'investment': 100000, 'selling_price': 90000
    },
    'Banana': {
        'min_yield': 300, 'max_yield': 450, 'avg_yield': 375,
        'investment': 180000, 'selling_price': 1500
    }
}

# Crop recommendation details
crop_details = {
    'Rice': 'Requires high rainfall and moderate temperature. Good for red or alluvial soil.',
    'Wheat': 'Grows best in moderate temperature with moderate rainfall. Suitable for alluvial soil.',
    'Cotton': 'Requires high temperature and moderate rainfall. Black soil is ideal.',
    'Sugarcane': 'Grows well in moderate to high temperature with good rainfall. Black soil is preferred.',
    'Jowar': 'Drought resistant, suitable for regions with less rainfall. Grows well in black soil.',
    'Bajra': 'Drought tolerant, grows in areas with less rainfall and high temperature. Red soil is suitable.',
    'Soybean': 'Requires moderate temperature and rainfall. Black soil is ideal.',
    'Tur Dal': 'Grows in regions with moderate rainfall. Red or black soil is suitable.',
    'Grapes': 'Requires moderate temperature with controlled irrigation. Red or black soil is preferred.',
    'Onion': 'Grows well in moderate temperature. Black soil is good for cultivation.',
    'Tomato': 'Requires moderate temperature with regular irrigation. Alluvial soil is suitable.',
    'Pomegranate': 'Grows in regions with less rainfall and moderate temperature. Red soil is ideal.',
    'Maize': 'Requires moderate temperature and rainfall. Red or alluvial soil is good.',
    'Vegetables': 'Grow well in moderate temperature with regular irrigation. Alluvial soil is ideal.',
    'Coconut': 'Requires high rainfall and temperature. Laterite soil is suitable.',
    'Mango': 'Grows well in high temperature with good rainfall. Laterite or red soil is ideal.',
    'Cashew': 'Requires high temperature and rainfall. Red or laterite soil is preferred.',
    'Banana': 'Grows well in high temperature with good water availability. Black soil is suitable.'
}

def predict_yield(crop, temperature, rainfall):
    """Simple yield prediction based on temperature and rainfall adjustments"""
    crop_info = crop_data[crop]
    base_yield = crop_info['avg_yield']
    
    # Adjust yield based on temperature and rainfall
    temp_factor = 1.0
    rain_factor = 1.0
    
    # Temperature adjustment
    if crop in ['Rice', 'Sugarcane', 'Coconut', 'Banana']:
        # Crops that prefer higher temperatures
        if temperature < 25:
            temp_factor = 0.9
        elif temperature > 30:
            temp_factor = 1.1
    elif crop in ['Wheat', 'Vegetables', 'Onion', 'Tomato']:
        # Crops that prefer moderate temperatures
        if 20 <= temperature <= 28:
            temp_factor = 1.1
        elif temperature > 30:
            temp_factor = 0.9
    
    # Rainfall adjustment
    if crop in ['Rice', 'Sugarcane', 'Coconut']:
        # Crops that need more rainfall
        if rainfall < 1000:
            rain_factor = 0.85
        elif rainfall > 1500:
            rain_factor = 1.15
    elif crop in ['Jowar', 'Bajra', 'Pomegranate']:
        # Drought-resistant crops
        if rainfall < 700:
            rain_factor = 0.95
        elif rainfall > 1200:
            rain_factor = 0.9
    
    # Calculate adjusted yield
    adjusted_yield = base_yield * temp_factor * rain_factor
    
    # Add some randomness to make it more realistic
    random_factor = np.random.uniform(0.95, 1.05)
    predicted_yield = adjusted_yield * random_factor
    
    return round(predicted_yield, 1)

@app.route('/')
def home():
    return render_template('index.html', districts=districts, soil_types=soil_types)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get form data
            district = request.form['district']
            temperature = float(request.form['temperature'])
            rainfall = float(request.form['rainfall'])
            soil_type = request.form['soil_type']
            
            # Encode categorical features
            district_encoded = le_district.transform([district])[0]
            soil_type_encoded = le_soil.transform([soil_type])[0]
            
            # Make prediction
            features = [[district_encoded, temperature, rainfall, soil_type_encoded]]
            prediction_encoded = model.predict(features)[0]
            predicted_crop = le_crop.inverse_transform([prediction_encoded])[0]
            
            # Get top 3 crops using prediction probabilities
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(features)[0]
                top_indices = probabilities.argsort()[-3:][::-1]  # Get indices of top 3 probabilities
                top_crops = [le_crop.inverse_transform([idx])[0] for idx in top_indices]
                top_probs = [probabilities[idx] for idx in top_indices]
            else:
                # Fallback if predict_proba is not available
                top_crops = [predicted_crop]
                top_probs = [1.0]
            
            # Prepare crop data for the template
            crops_data = []
            for i, crop in enumerate(top_crops):
                if i < len(top_probs):
                    confidence = round(top_probs[i] * 100, 1)
                else:
                    confidence = "N/A"
                
                # Get crop information
                crop_info = crop_data.get(crop, {
                    'min_yield': 0, 'max_yield': 0, 'avg_yield': 0,
                    'investment': 0, 'selling_price': 0
                })
                
                # Predict yield for this crop
                predicted_yield = predict_yield(crop, temperature, rainfall)
                
                # Calculate profit
                estimated_revenue = predicted_yield * crop_info['selling_price']
                estimated_profit = estimated_revenue - crop_info['investment']
                
                crops_data.append({
                    'name': crop,
                    'confidence': confidence,
                    'description': crop_details.get(crop, ''),
                    'min_yield': crop_info['min_yield'],
                    'max_yield': crop_info['max_yield'],
                    'avg_yield': crop_info['avg_yield'],
                    'predicted_yield': predicted_yield,
                    'investment': crop_info['investment'],
                    'selling_price': crop_info['selling_price'],
                    'estimated_revenue': estimated_revenue,
                    'estimated_profit': estimated_profit
                })
            
            return render_template('result.html', 
                                  district=district, 
                                  temperature=temperature, 
                                  rainfall=rainfall, 
                                  soil_type=soil_type, 
                                  crops_data=crops_data,
                                  selected_crop_index=0)  # Default to first crop
                                  
        except Exception as e:
            print(f"Error: {str(e)}")
            return render_template('result.html', error=str(e))

@app.route('/crop_details', methods=['POST'])
def crop_details_route():
    if request.method == 'POST':
        try:
            # Get form data
            district = request.form['district']
            temperature = float(request.form['temperature'])
            rainfall = float(request.form['rainfall'])
            soil_type = request.form['soil_type']
            selected_crop = request.form['selected_crop']
            selected_crop_index = int(request.form['selected_crop_index'])
            
            # Encode categorical features (needed for prediction)
            district_encoded = le_district.transform([district])[0]
            soil_type_encoded = le_soil.transform([soil_type])[0]
            
            # Make prediction to get the top crops again
            features = [[district_encoded, temperature, rainfall, soil_type_encoded]]
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(features)[0]
                top_indices = probabilities.argsort()[-3:][::-1]
                top_crops = [le_crop.inverse_transform([idx])[0] for idx in top_indices]
                top_probs = [probabilities[idx] for idx in top_indices]
            else:
                prediction_encoded = model.predict(features)[0]
                predicted_crop = le_crop.inverse_transform([prediction_encoded])[0]
                top_crops = [predicted_crop]
                top_probs = [1.0]
            
            # Prepare crop data for the template
            crops_data = []
            for i, crop in enumerate(top_crops):
                if i < len(top_probs):
                    confidence = round(top_probs[i] * 100, 1)
                else:
                    confidence = "N/A"
                
                # Get crop information
                crop_info = crop_data.get(crop, {
                    'min_yield': 0, 'max_yield': 0, 'avg_yield': 0,
                    'investment': 0, 'selling_price': 0
                })
                
                # Predict yield for this crop
                predicted_yield = predict_yield(crop, temperature, rainfall)
                
                # Calculate profit
                estimated_revenue = predicted_yield * crop_info['selling_price']
                estimated_profit = estimated_revenue - crop_info['investment']
                
                crops_data.append({
                    'name': crop,
                    'confidence': confidence,
                    'description': crop_details.get(crop, ''),
                    'min_yield': crop_info['min_yield'],
                    'max_yield': crop_info['max_yield'],
                    'avg_yield': crop_info['avg_yield'],
                    'predicted_yield': predicted_yield,
                    'investment': crop_info['investment'],
                    'selling_price': crop_info['selling_price'],
                    'estimated_revenue': estimated_revenue,
                    'estimated_profit': estimated_profit
                })
            
            return render_template('result.html', 
                                  district=district, 
                                  temperature=temperature, 
                                  rainfall=rainfall, 
                                  soil_type=soil_type, 
                                  crops_data=crops_data,
                                  selected_crop_index=selected_crop_index)
                                  
        except Exception as e:
            return render_template('result.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)