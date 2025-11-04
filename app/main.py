"""
MLOps 101: FastAPI Application for Model Serving
This file creates a REST API to serve our trained machine learning model.
FastAPI automatically generates interactive API documentation.
"""

# Import necessary libraries
from fastapi import FastAPI, HTTPException  # FastAPI framework for building APIs
from pydantic import BaseModel  # For data validation and serialization
import pickle  # To load the saved model
import os  # For file path operations
import numpy as np  # For numerical operations

# Create a FastAPI application instance
# FastAPI is a modern Python web framework for building APIs
app = FastAPI(
    title="Student Score Prediction API",  # Title shown in API documentation
    description="Predict student average scores based on study habits",  # Description
    version="1.0.0"  # API version
)

# Define the input data model using Pydantic
# This ensures that incoming requests have the correct data structure and types
class StudentData(BaseModel):
    """
    Pydantic model that defines the expected input format for predictions.
    This acts as a contract for what data the API expects.
    """
    absence_days: float  # Number of days the student was absent
    weekly_self_study_hours: float  # Hours per week spent on self-study
    part_time_job: int  # Binary: 1 if has part-time job, 0 if not
    
    # Optional: This allows FastAPI to generate example values in documentation
    class Config:
        schema_extra = {
            "example": {
                "absence_days": 3,
                "weekly_self_study_hours": 15,
                "part_time_job": 0
            }
        }

# Global variable to store the loaded model
# This will be loaded once when the app starts (not on every request)
model = None

# Define a function to load the model when the app starts
# This runs once when the FastAPI server starts up
def load_model():
    """
    Load the trained model from the pickle file.
    This function is called when the application starts.
    """
    global model  # Use the global model variable
    
    # Path to the saved model file
    model_path = os.path.join('models', 'model.pkl')
    
    # Check if model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Please train the model first by running: python src/train.py"
        )
    
    # Open and load the model from pickle file
    with open(model_path, 'rb') as f:  # 'rb' means read in binary mode
        model = pickle.load(f)  # Load the model object from file
    
    print(f"✅ Model loaded successfully from {model_path}")

# This function runs when the FastAPI application starts
# It's called automatically by FastAPI
@app.on_event("startup")
async def startup_event():
    """
    Startup event handler.
    This runs once when the server starts, before handling any requests.
    """
    load_model()  # Load the model when app starts
    print(" FastAPI server started and model is ready!")

# Define the root endpoint
# This is the default endpoint that users see when they visit the API
@app.get("/")
async def root():
    """
    Root endpoint - returns a welcome message.
    This is like the homepage of your API.
    """
    return {
        "message": "Welcome to Student Score Prediction API",
        "endpoints": {
            "/": "This message",
            "/predict": "POST - Make predictions",
            "/docs": "Interactive API documentation",
            "/health": "Health check endpoint"
        }
    }

# Define a health check endpoint
# This is useful for monitoring and checking if the API is running
@app.get("/health")
async def health():
    """
    Health check endpoint.
    Returns the status of the API and model.
    """
    if model is None:
        return {"status": "unhealthy", "message": "Model not loaded"}
    return {"status": "healthy", "message": "API is ready to make predictions"}

# Define the prediction endpoint
# This is the main endpoint where users send data to get predictions
@app.post("/predict")
async def predict(student_data: StudentData):
    """
    Predict student average score based on input features.
    
    Args:
        student_data: StudentData object containing:
            - absence_days: Number of days absent
            - weekly_self_study_hours: Hours per week studying
            - part_time_job: 1 if has job, 0 if not
    
    Returns:
        Dictionary containing the predicted average score
    """
    # Check if model is loaded
    if model is None:
        # If model not loaded, return HTTP 500 error
        raise HTTPException(
            status_code=500, 
            detail="Model not loaded. Please ensure the model file exists."
        )
    
    # Convert the input data to a numpy array
    # The model expects data in a specific format (2D array)
    # Reshape to (1, -1) because model expects multiple samples, even if just one
    input_features = np.array([
        [
            student_data.absence_days,  # First feature
            student_data.weekly_self_study_hours,  # Second feature
            student_data.part_time_job  # Third feature
        ]
    ])
    
    # Make prediction using the loaded model
    # predict() method takes features and returns predicted target value
    prediction = model.predict(input_features)
    
    # Extract the single prediction value (since we only sent one sample)
    predicted_score = prediction[0]
    
    # Return the prediction as a JSON response
    return {
        "predicted_average_score": round(float(predicted_score), 2),  # Round to 2 decimal places
        "input_features": {
            "absence_days": student_data.absence_days,
            "weekly_self_study_hours": student_data.weekly_self_study_hours,
            "part_time_job": student_data.part_time_job
        }
    }

