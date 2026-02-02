# 🏠 House Price Prediction using Linear Regression

A machine learning project that predicts house prices based on various features using **Linear Regression** algorithm.

## 📋 Project Overview

This project demonstrates the complete machine learning workflow:
- Data preprocessing and exploration
- Feature engineering and scaling
- Model training and evaluation
- Visualization of results
- Making predictions on new data

## 🎯 Features Used for Prediction

1. **Number of Rooms** - Total bedrooms in the house
2. **Size (Square Feet)** - Total area of the house
3. **Location Score** - Quality of location (1-10 scale)
4. **Age (Years)** - Age of the property
5. **Number of Bathrooms** - Total bathrooms
6. **Garage** - Availability of garage (Yes/No)
7. **Garden** - Availability of garden (Yes/No)

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/palaksoni7828285074-ctrl/-house_price_prediction.git
cd house_price_prediction
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

## 📊 Usage

### 1. Train the Model
Run the training script to build and save the model:
```bash
python train_model.py
```

This will:
- Load or create the dataset
- Preprocess the data
- Train the Linear Regression model
- Generate performance visualizations
- Save the trained model

### 2. Make Predictions
Run the prediction script:
```bash
python predict.py
```

This will:
- Load the trained model
- Show example predictions
- Allow you to input custom house details for prediction

## 📁 Project Structure
```
house_price_prediction/
│
├── data/
│   └── house_data.csv              # Dataset
│
├── models/
│   ├── house_price_model.pkl       # Trained Linear Regression model
│   ├── scaler.pkl                  # Feature scaler
│   ├── feature_names.pkl           # Feature names list
│   └── model_summary.txt           # Model performance summary
│
├── train_model.py                  # Model training script
├── predict.py                      # Prediction script
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore file
└── README.md                       # Project documentation
```

## 📈 Model Performance

**Test Results:**
- **R² Score**: 0.8922 (89.22% accuracy)
- **RMSE**: $51,510.83
- **MAE**: $40,323.11

### Feature Importance (Top 3)
1. **Size (sqft)** - Highest impact on price
2. **Location Score** - Second most important
3. **Number of Rooms** - Third most important

## 📊 Visualizations

The project generates three visualization files:

1. **model_evaluation.png**
   - Actual vs Predicted prices scatter plot
   - Residual plot showing prediction errors

2. **feature_importance.png**
   - Bar chart showing which features impact price most

3. **price_distribution.png**
   - Histogram comparing actual and predicted price distributions

## 💡 Example Predictions

### Budget Home
- Rooms: 2, Size: 1,000 sqft, Location: 5/10
- **Predicted Price: ~$280,000**

### Family Home
- Rooms: 4, Size: 2,000 sqft, Location: 7.5/10
- **Predicted Price: ~$520,000**

### Luxury Villa
- Rooms: 6, Size: 4,000 sqft, Location: 9.5/10
- **Predicted Price: ~$810,000**

## 🔧 Technologies Used

- **Python 3.x**
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning
- **Matplotlib & Seaborn** - Data visualization
- **Pickle** - Model serialization

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ End-to-end machine learning pipeline
- ✅ Data preprocessing and feature engineering
- ✅ Linear regression implementation
- ✅ Model evaluation and validation
- ✅ Data visualization techniques
- ✅ Python best practices and project structure

## 👨‍💻 Author

**Palak Soni**
- QSkill Python Development Internship
- January 2026
- ID: qspy2026012070

## 📄 License

This project is created for educational purposes as part of the QSkill Internship program.

## 📧 Contact

For questions or feedback regarding this project, feel free to reach out!

---

**⭐ If you found this project helpful, please give it a star!**