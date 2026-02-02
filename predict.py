# predict.py

import pandas as pd
import numpy as np
import pickle
import os

print("=" * 70)
print("🏠 HOUSE PRICE PREDICTION SYSTEM")
print("=" * 70)

# Load model and artifacts
print("\n📂 Loading trained model and artifacts...")
try:
    with open('models/house_price_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    print("✅ Model loaded successfully!")
    print(f"   Features used: {len(feature_names)}")
except FileNotFoundError:
    print("❌ Error: Model files not found!")
    print("   Please run 'python train_model.py' first to train the model.")
    exit()

def predict_house_price(features_dict):
    """
    Predict house price based on input features
    
    Parameters:
    -----------
    features_dict : dict
        Dictionary containing feature values
    
    Returns:
    --------
    float : Predicted house price
    """
    # Create DataFrame from input
    input_df = pd.DataFrame([features_dict])
    
    # Ensure all required features are present
    for feature in feature_names:
        if feature not in input_df.columns:
            input_df[feature] = 0
    
    # Reorder columns to match training data
    input_df = input_df[feature_names]
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    
    return prediction

# Example Predictions
print("\n" + "=" * 70)
print("📊 EXAMPLE PREDICTIONS")
print("=" * 70)

examples = [
    {
        'name': 'Budget Home',
        'features': {
            'num_rooms': 2,
            'size_sqft': 1000,
            'location_score': 5.0,
            'age_years': 15,
            'num_bathrooms': 1,
            'has_garage': 0,
            'has_garden': 0
        }
    },
    {
        'name': 'Family Home',
        'features': {
            'num_rooms': 4,
            'size_sqft': 2000,
            'location_score': 7.5,
            'age_years': 5,
            'num_bathrooms': 2,
            'has_garage': 1,
            'has_garden': 1
        }
    },
    {
        'name': 'Luxury Villa',
        'features': {
            'num_rooms': 6,
            'size_sqft': 4000,
            'location_score': 9.5,
            'age_years': 1,
            'num_bathrooms': 4,
            'has_garage': 1,
            'has_garden': 1
        }
    }
]

for idx, example in enumerate(examples, 1):
    price = predict_house_price(example['features'])
    print(f"\n🏡 Example {idx}: {example['name']}")
    print(f"   Rooms: {example['features']['num_rooms']}")
    print(f"   Size: {example['features']['size_sqft']:,} sqft")
    print(f"   Location Score: {example['features']['location_score']}/10")
    print(f"   Age: {example['features']['age_years']} years")
    print(f"   Bathrooms: {example['features']['num_bathrooms']}")
    print(f"   Garage: {'Yes' if example['features']['has_garage'] else 'No'}")
    print(f"   Garden: {'Yes' if example['features']['has_garden'] else 'No'}")
    print(f"   💰 Predicted Price: ${price:,.2f}")

# Interactive Custom Prediction
print("\n" + "=" * 70)
print("🎯 CUSTOM HOUSE PRICE PREDICTION")
print("=" * 70)
print("\nEnter house details to get price prediction:\n")

try:
    custom_features = {}
    
    custom_features['num_rooms'] = int(input("1️⃣  Number of rooms (1-7): "))
    custom_features['size_sqft'] = int(input("2️⃣  Size in square feet (500-5000): "))
    custom_features['location_score'] = float(input("3️⃣  Location score (1-10): "))
    custom_features['age_years'] = int(input("4️⃣  Age of house in years (0-50): "))
    custom_features['num_bathrooms'] = int(input("5️⃣  Number of bathrooms (1-4): "))
    custom_features['has_garage'] = int(input("6️⃣  Has garage? (1=Yes, 0=No): "))
    custom_features['has_garden'] = int(input("7️⃣  Has garden? (1=Yes, 0=No): "))
    
    custom_price = predict_house_price(custom_features)
    
    print("\n" + "=" * 70)
    print("✅ PREDICTION RESULT")
    print("=" * 70)
    print(f"\n💰 Estimated House Price: ${custom_price:,.2f}")
    
    # Price range
    lower_bound = custom_price * 0.95
    upper_bound = custom_price * 1.05
    print(f"📊 Price Range (±5%): ${lower_bound:,.2f} - ${upper_bound:,.2f}")
    
    print("\n" + "=" * 70)
    print("Thank you for using House Price Prediction System! 🏠")
    print("=" * 70 + "\n")
    
except KeyboardInterrupt:
    print("\n\n⚠️  Prediction cancelled by user.")
except ValueError as e:
    print(f"\n❌ Invalid input! Please enter numeric values only.")
except Exception as e:
    print(f"\n❌ Error occurred: {str(e)}")