# train_model.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import warnings
import os
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 70)
print("🏠 HOUSE PRICE PREDICTION - LINEAR REGRESSION MODEL")
print("=" * 70)

# Create directories if they don't exist
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Step 1: Load or Create Dataset
print("\n📂 Step 1: Loading Dataset...")
try:
    df = pd.read_csv('data/house_data.csv')
    print(f"✅ Dataset loaded successfully from Kaggle!")
    print(f"📊 Dataset shape: {df.shape}")
except FileNotFoundError:
    print("⚠️  Dataset not found. Creating sample dataset...")
    np.random.seed(42)
    n_samples = 1000
    
    df = pd.DataFrame({
        'num_rooms': np.random.randint(1, 8, n_samples),
        'size_sqft': np.random.randint(500, 5000, n_samples),
        'location_score': np.random.uniform(1, 10, n_samples),
        'age_years': np.random.randint(0, 50, n_samples),
        'num_bathrooms': np.random.randint(1, 5, n_samples),
        'has_garage': np.random.choice([0, 1], n_samples),
        'has_garden': np.random.choice([0, 1], n_samples),
    })
    
    # Create realistic target variable
    df['price'] = (
        50000 + 
        df['num_rooms'] * 15000 + 
        df['size_sqft'] * 100 + 
        df['location_score'] * 20000 + 
        df['num_bathrooms'] * 10000 +
        df['has_garage'] * 25000 +
        df['has_garden'] * 15000 -
        df['age_years'] * 1000 +
        np.random.normal(0, 50000, n_samples)
    )
    
    df.to_csv('data/house_data.csv', index=False)
    print(f"✅ Sample dataset created and saved!")
    print(f"📊 Dataset shape: {df.shape}")

# Step 2: Data Exploration
print("\n🔍 Step 2: Data Exploration...")
print("\n📋 First 5 rows:")
print(df.head())

print("\n📈 Statistical Summary:")
print(df.describe())

print("\n🔢 Data Types:")
print(df.dtypes)

print("\n❌ Missing Values:")
missing_values = df.isnull().sum()
print(missing_values)

# Step 3: Data Preprocessing
print("\n🧹 Step 3: Data Preprocessing...")

# Handle missing values
if df.isnull().sum().sum() > 0:
    print("⚠️  Handling missing values...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    print("✅ Missing values handled!")

# Identify target column
if 'price' in df.columns:
    target_column = 'price'
elif 'Price' in df.columns:
    target_column = 'Price'
else:
    price_columns = [col for col in df.columns if 'price' in col.lower()]
    if price_columns:
        target_column = price_columns[0]
    else:
        print("❌ Error: No price column found!")
        exit()

# Separate features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Handle categorical variables
categorical_cols = X.select_dtypes(include=['object']).columns
if len(categorical_cols) > 0:
    print(f"🔄 Converting categorical columns: {list(categorical_cols)}")
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

print(f"✅ Number of features: {X.shape[1]}")
print(f"✅ Target variable: {target_column}")
print(f"✅ Feature names: {list(X.columns)}")

# Step 4: Train-Test Split
print("\n✂️  Step 4: Splitting Data into Train and Test Sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"📊 Training samples: {X_train.shape[0]}")
print(f"📊 Testing samples: {X_test.shape[0]}")

# Step 5: Feature Scaling
print("\n⚖️  Step 5: Feature Scaling...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features scaled using StandardScaler!")

# Step 6: Model Training
print("\n🤖 Step 6: Training Linear Regression Model...")
model = LinearRegression()
model.fit(X_train_scaled, y_train)
print("✅ Model trained successfully!")
print(f"   Intercept: ${model.intercept_:,.2f}")

# Step 7: Model Evaluation
print("\n📊 Step 7: Model Evaluation...")

# Make predictions
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

# Calculate metrics
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

print("\n📈 Training Set Performance:")
print(f"   R² Score: {train_r2:.4f} ({train_r2*100:.2f}%)")
print(f"   RMSE: ${train_rmse:,.2f}")
print(f"   MAE: ${train_mae:,.2f}")

print("\n📈 Testing Set Performance:")
print(f"   R² Score: {test_r2:.4f} ({test_r2*100:.2f}%)")
print(f"   RMSE: ${test_rmse:,.2f}")
print(f"   MAE: ${test_mae:,.2f}")

# Feature Importance
print("\n🎯 Feature Importance (Top 10):")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print(feature_importance.head(10).to_string(index=False))

# Step 8: Create Visualizations
print("\n📊 Step 8: Creating Visualizations...")

# Figure 1: Actual vs Predicted & Residuals
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Actual vs Predicted
axes[0].scatter(y_test, y_test_pred, alpha=0.6, color='dodgerblue', 
                edgecolors='navy', s=50)
axes[0].plot([y_test.min(), y_test.max()], 
             [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Price ($)', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Predicted Price ($)', fontsize=13, fontweight='bold')
axes[0].set_title('Actual vs Predicted House Prices\n' + 
                  f'R² Score: {test_r2:.4f}', 
                  fontsize=15, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Plot 2: Residual Plot
residuals = y_test - y_test_pred
axes[1].scatter(y_test_pred, residuals, alpha=0.6, color='green', 
                edgecolors='darkgreen', s=50)
axes[1].axhline(y=0, color='red', linestyle='--', lw=2, label='Zero Error')
axes[1].set_xlabel('Predicted Price ($)', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Residuals ($)', fontsize=13, fontweight='bold')
axes[1].set_title('Residual Plot\n' + 
                  f'RMSE: ${test_rmse:,.2f}', 
                  fontsize=15, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
print("✅ Saved: model_evaluation.png")
plt.close()

# Figure 2: Feature Importance
plt.figure(figsize=(12, 8))
top_10 = feature_importance.head(10)
colors = ['#FF6B6B' if x < 0 else '#4ECDC4' for x in top_10['Coefficient']]
plt.barh(top_10['Feature'], top_10['Coefficient'], color=colors, 
         edgecolor='black', linewidth=1.5)
plt.xlabel('Coefficient Value', fontsize=13, fontweight='bold')
plt.ylabel('Features', fontsize=13, fontweight='bold')
plt.title('Top 10 Most Important Features\n(Impact on House Price)', 
          fontsize=15, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("✅ Saved: feature_importance.png")
plt.close()

# Figure 3: Distribution of Predictions
plt.figure(figsize=(12, 6))
plt.hist(y_test, bins=30, alpha=0.5, label='Actual Prices', 
         color='blue', edgecolor='black')
plt.hist(y_test_pred, bins=30, alpha=0.5, label='Predicted Prices', 
         color='orange', edgecolor='black')
plt.xlabel('House Price ($)', fontsize=13, fontweight='bold')
plt.ylabel('Frequency', fontsize=13, fontweight='bold')
plt.title('Distribution: Actual vs Predicted Prices', 
          fontsize=15, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('price_distribution.png', dpi=300, bbox_inches='tight')
print("✅ Saved: price_distribution.png")
plt.close()

# Step 9: Save Model and Artifacts
print("\n💾 Step 9: Saving Model and Artifacts...")

# Save model
with open('models/house_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("✅ Saved: models/house_price_model.pkl")

# Save scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✅ Saved: models/scaler.pkl")

# Save feature names
with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)
print("✅ Saved: models/feature_names.pkl")

# Save model summary
with open('models/model_summary.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("HOUSE PRICE PREDICTION MODEL - SUMMARY\n")
    f.write("="*70 + "\n\n")
    f.write(f"Model: Linear Regression\n")
    f.write(f"Training Date: 02-02-2026\n\n")
    f.write(f"Dataset:\n")
    f.write(f"  - Total Samples: {len(df)}\n")
    f.write(f"  - Training Samples: {len(X_train)}\n")
    f.write(f"  - Testing Samples: {len(X_test)}\n")
    f.write(f"  - Features: {X.shape[1]}\n\n")
    f.write(f"Performance Metrics:\n")
    f.write(f"  - Test R² Score: {test_r2:.4f}\n")
    f.write(f"  - Test RMSE: ${test_rmse:,.2f}\n")
    f.write(f"  - Test MAE: ${test_mae:,.2f}\n\n")
    f.write(f"Top 5 Important Features:\n")
    for idx, row in feature_importance.head(5).iterrows():
        f.write(f"  - {row['Feature']}: {row['Coefficient']:.2f}\n")

print("✅ Saved: models/model_summary.txt")

# Step 10: Final Summary
print("\n" + "="*70)
print("✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("="*70)
print(f"\n📌 Key Metrics Summary:")
print(f"   ✓ Test R² Score: {test_r2:.4f} ({test_r2*100:.2f}% accuracy)")
print(f"   ✓ Test RMSE: ${test_rmse:,.2f}")
print(f"   ✓ Average Error: ${test_mae:,.2f}")
print(f"\n📂 Generated Files:")
print(f"   ✓ model_evaluation.png")
print(f"   ✓ feature_importance.png")
print(f"   ✓ price_distribution.png")
print(f"   ✓ models/house_price_model.pkl")
print(f"   ✓ models/scaler.pkl")
print(f"   ✓ models/feature_names.pkl")
print(f"   ✓ models/model_summary.txt")
print("\n🎯 Your model is ready for predictions!")
print("   Run: python predict.py")
print("="*70 + "\n")