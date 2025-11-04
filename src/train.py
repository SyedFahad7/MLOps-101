"""
MLOps 101: Model Training Script
This script trains a Linear Regression model to predict student scores
and uses MLflow to track experiments.
"""

# Import necessary libraries
import pandas as pd  # For data manipulation and analysis
import numpy as np  # For numerical operations
from sklearn.model_selection import train_test_split  # To split data into train/test sets
from sklearn.linear_model import LinearRegression  # The machine learning model we'll use
from sklearn.metrics import mean_squared_error, r2_score  # Metrics to evaluate model performance
import pickle  # To save the trained model
import mlflow  # For experiment tracking and model versioning
import mlflow.sklearn  # MLflow integration for scikit-learn models
import os  # For file path operations

# Set the MLflow tracking URI (where experiments will be stored)
# 'mlruns' is the default local directory for MLflow
mlflow.set_tracking_uri("file:./mlruns")

# Start an MLflow experiment run
# This creates a new experiment tracking session
with mlflow.start_run():
    
    # Load the dataset from CSV file
    # pd.read_csv reads the CSV file and converts it into a pandas DataFrame
    df = pd.read_csv('data/student_scores.csv')
    
    # Display first few rows to understand the data structure
    print("Dataset shape:", df.shape)  # Shows number of rows and columns
    print("\nFirst 5 rows:")
    print(df.head())
    
    # Check for missing values and handle them
    # Linear Regression cannot handle NaN values, so we need to clean the data
    print("\nChecking for missing values...")
    print(df.isnull().sum())  # Show count of missing values per column
    
    # Select features (input variables) for the model
    # Numerical features that might influence student scores
    # Independent variables (X) that will help predict the target
    feature_columns = [
        'absence_days',
        'weekly_self_study_hours',
        'part_time_job' 
    ]
    
    # Extract target variable (y) - this is what we want to predict
    # predicting average score across all subjects
    score_columns = ['math_score', 'history_score', 'physics_score', 
                     'chemistry_score', 'biology_score', 'english_score', 'geography_score']
    df['average_score'] = df[score_columns].mean(axis=1)
    
    # Convert categorical column 'part_time_job' to numerical (Yes=1, No=0)
    # Check what unique values exist first
    unique_jobs = df['part_time_job'].unique()
    print(f"\nUnique values in part_time_job: {unique_jobs}")
    
    # Convert to string and normalize - handle Yes/yes/YES and No/no/NO
    df['part_time_job'] = df['part_time_job'].astype(str).str.strip().str.title()
    # Map to binary: Yes=1, everything else=0
    df['part_time_job'] = df['part_time_job'].map({'Yes': 1, 'No': 0}).fillna(0)
    
    # Fill missing values in numerical columns with median (more robust than mean)
    # This handles missing values in absence_days and weekly_self_study_hours
    for col in ['absence_days', 'weekly_self_study_hours']:
        if df[col].isnull().any():
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)
            print(f"Filled missing values in {col} with median: {median_value}")
    
    # Extract features (X) - these are the input variables
    X = df[feature_columns].copy()
    
    # Convert to numeric, coercing errors to NaN, then fill any NaN
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())
    
    # Align y with X
    y = df.loc[X.index, 'average_score']
    
    # Final check - ensure no NaN values remain
    if X.isnull().any().any():
        print("Warning: Still have NaN values, filling with median...")
        X = X.fillna(X.median())
    
    print(f"\nFinal dataset shape: {X.shape}")
    print(f"Features summary:\n{X.describe()}")
    
    # Split the data into training and testing sets
    # 80% for training, 20% for testing
    # random_state=42 ensures reproducibility (same split every time)
    # test_size=0.2 means 20% of data goes to testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Creating a Linear Regression model
    model = LinearRegression()
    
    # Train the model using training data
    # fit() learns the relationship between features (X_train) and target (y_train)
    model.fit(X_train, y_train)
    
    # Make predictions on training set (to see how well model learned)
    y_train_pred = model.predict(X_train)
    
    # Make predictions on test set (to see how well model generalizes)
    y_test_pred = model.predict(X_test)
    
    # Calculate Mean Squared Error (MSE) for training set
    # MSE measures average squared difference between actual and predicted values
    # Lower MSE is better
    train_mse = mean_squared_error(y_train, y_train_pred)
    
    # Calculate MSE for test set
    test_mse = mean_squared_error(y_test, y_test_pred)
    
    # Calculate R² score for training set
    # R² measures how well the model fits the data (0 to 1, higher is better)
    # R² = 1 means perfect predictions, R² = 0 means model is no better than average
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Calculate R² score for test set
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Print metrics to console for quick viewing
    print("\n=== Model Performance ===")
    print(f"Training MSE: {train_mse:.2f}")
    print(f"Test MSE: {test_mse:.2f}")
    print(f"Training R²: {train_r2:.2f}")
    print(f"Test R²: {test_r2:.2f}")
    
    # Log parameters to MLflow
    # Parameters are inputs that affect the model (
    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_param("features", str(feature_columns))
    mlflow.log_param("train_test_split", "80/20")
    
    # Log metrics to MLflow
    # Metrics are outputs that measure model performance
    mlflow.log_metric("train_mse", train_mse)
    mlflow.log_metric("test_mse", test_mse)
    mlflow.log_metric("train_r2", train_r2)
    mlflow.log_metric("test_r2", test_r2)
    
    # Save the trained model as a pickle file
    # Pickle serializes Python objects to binary format
    # This allows us to save the model and load it later for predictions
    model_dir = 'models'
    os.makedirs(model_dir, exist_ok=True)  # Create directory if it doesn't exist
    model_path = os.path.join(model_dir, 'model.pkl')
    
    with open(model_path, 'wb') as f:  # 'wb' means write in binary mode
        pickle.dump(model, f)  # Save the model object to file
    
    print(f"\nModel saved to: {model_path}")
    
    # Log the model artifact to MLflow
    # This saves the model in MLflow's artifact store for versioning
    mlflow.sklearn.log_model(model, "model")
    
    # Also log the pickle file as an artifact
    mlflow.log_artifact(model_path)
    
    print("\n Training completed! Check MLflow UI: mlflow ui")

