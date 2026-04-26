import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

def main():
    print("Loading data...")
    df = pd.read_csv('car_prediction_data.csv')
    
    # Data Cleaning & Feature Engineering
    print("Cleaning data...")
    # 1. Calculate Age
    df['Age'] = 2024 - df['Year']
    
    # 2. Drop redundant/irrelevant columns
    # We drop Car_Name because it has too many unique values for a simple model.
    # We drop Year because we now have Age.
    df = df.drop(['Car_Name', 'Year'], axis=1)
    
    # Split features and target
    X = df.drop('Selling_Price', axis=1)
    y = df['Selling_Price']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define preprocessing
    # Numerical features
    num_features = ['Present_Price', 'Kms_Driven', 'Owner', 'Age']
    # Categorical features
    cat_features = ['Fuel_Type', 'Seller_Type', 'Transmission']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
        ])
        
    # Define models to try
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_r2 = -float('inf')
    best_model_name = ""
    
    print("\nTraining and Evaluating Models:")
    for name, model in models.items():
        # Create pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', model)
        ])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Evaluate
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        print(f"{name}:")
        print(f"  R2 Score: {r2:.4f}")
        print(f"  MSE:      {mse:.4f}")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model = pipeline
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with R2 Score: {best_r2:.4f}")
    
    # Save the best model
    model_path = 'car_price_model.pkl'
    joblib.dump(best_model, model_path)
    print(f"Saved the best model pipeline to {model_path}")

if __name__ == "__main__":
    main()
