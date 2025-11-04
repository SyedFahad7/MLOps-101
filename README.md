# MLOps 101: Code → Model → Deploy 🚀

A beginner-friendly MLOps project that demonstrates the complete machine learning lifecycle: from training a model to deploying it as a REST API.

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Project Components](#project-components)
- [Troubleshooting](#troubleshooting)

## 🎯 Project Overview

This project demonstrates how to:

1. **Train** a machine learning model (Linear Regression) to predict student average scores
2. **Track** experiments using MLflow
3. **Version** data and models using DVC
4. **Serve** the model via a FastAPI REST API
5. **Containerize** the application using Docker

### Model Details

- **Algorithm**: Linear Regression (scikit-learn)
- **Features**: 
  - `absence_days`: Number of days absent
  - `weekly_self_study_hours`: Hours spent studying per week
  - `part_time_job`: Binary indicator (1 = has job, 0 = no job)
- **Target**: Average score across all subjects (math, history, physics, chemistry, biology, english, geography)

## 📁 Project Structure

```
mlops-101/
│
├── data/
│   └── student_scores.csv          # Dataset (you'll add your Kaggle dataset here)
│
├── src/
│   └── train.py                    # Model training script with MLflow tracking
│
├── app/
│   └── main.py                     # FastAPI application for model serving
│
├── models/
│   └── model.pkl                   # Trained model (generated after training)
│
├── mlruns/                         # MLflow experiment tracking (auto-generated)
│
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Docker configuration for containerization
├── dvc.yaml                        # DVC pipeline configuration
└── README.md                       # This file
```

## 🔧 Prerequisites

Before you begin, ensure you have the following installed:

1. **Python 3.11+** 
   - Download from [python.org](https://www.python.org/downloads/)
   - Verify: `python --version`

2. **Docker Desktop**
   - Download from [docker.com](https://www.docker.com/products/docker-desktop/)
   - Verify: `docker --version`

3. **Git** (optional, for version control)
   - Download from [git-scm.com](https://git-scm.com/downloads)

## 📦 Installation

### Step 1: Create Virtual Environment (Recommended)

```bash
# Create a virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

### Step 3: Prepare Your Dataset

1. Download your dataset from Kaggle
2. Place it in the `data/` folder as `student_scores.csv`
3. Ensure it has the columns mentioned in the project description

## 🚀 Usage

### Step 1: Train the Model

```bash
# Run the training script
python src/train.py
```

**What happens:**
- Loads the dataset from `data/student_scores.csv`
- Splits data into training (80%) and testing (20%) sets
- Trains a Linear Regression model
- Calculates metrics (MSE, R²)
- Saves model to `models/model.pkl`
- Logs everything to MLflow

**Expected Output:**
```
Dataset shape: (X, Y)
First 5 rows: ...
=== Model Performance ===
Training MSE: XX.XX
Test MSE: XX.XX
Training R²: X.XX
Test R²: X.XX

Model saved to: models/model.pkl
✅ Training completed! Check MLflow UI: mlflow ui
```

### Step 2: View MLflow Experiments

```bash
# Start MLflow UI to view experiments
mlflow ui

# Open your browser and go to:
# http://localhost:5000
```

**What you can see:**
- All experiment runs
- Parameters used
- Metrics (MSE, R²)
- Model artifacts

### Step 3: Run the FastAPI Application

```bash
# Start the FastAPI server
uvicorn app.main:app --reload

# Or using Python module syntax:
python -m uvicorn app.main:app --reload
```

**Expected Output:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
✅ Model loaded successfully from models/model.pkl
🚀 FastAPI server started and model is ready!
```

### Step 4: Test the API

#### Option A: Using Browser
- Visit: `http://localhost:8000` (root endpoint)
- Visit: `http://localhost:8000/docs` (interactive API documentation)

#### Option B: Using curl (Command Line)

```bash
# Health check
curl http://localhost:8000/health

# Make a prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d "{\"absence_days\": 3, \"weekly_self_study_hours\": 15, \"part_time_job\": 0}"
```

#### Option C: Using Python

```python
import requests

# Make a prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "absence_days": 3,
        "weekly_self_study_hours": 15,
        "part_time_job": 0
    }
)

print(response.json())
```

**Expected Response:**
```json
{
    "predicted_average_score": 85.23,
    "input_features": {
        "absence_days": 3,
        "weekly_self_study_hours": 15,
        "part_time_job": 0
    }
}
```

### Step 5: Use DVC for Versioning (Optional)

```bash
# Initialize DVC repository
dvc init

# Add data file to DVC tracking
dvc add data/student_scores.csv

# Add model to DVC tracking
dvc add models/model.pkl

# Run the DVC pipeline
dvc repro

# Push to remote storage (if configured)
dvc push
```

### Step 6: Build and Run with Docker

```bash
# Build the Docker image
docker build -t student-score-api .

# Run the container
docker run -p 8000:8000 student-score-api
```

**What happens:**
- Docker builds an image containing your app and dependencies
- Container runs the FastAPI server
- Access API at: `http://localhost:8000`

**Test the Dockerized API:**
```bash
curl http://localhost:8000/health
```

## 🧩 Project Components

### 1. `src/train.py`
- Loads and preprocesses data
- Trains Linear Regression model
- Evaluates model performance
- Logs experiments to MLflow
- Saves model as pickle file

### 2. `app/main.py`
- FastAPI REST API application
- `/predict` endpoint for making predictions
- `/health` endpoint for status checks
- Auto-loads model on startup

### 3. `Dockerfile`
- Containerizes the FastAPI application
- Includes all dependencies
- Exposes port 8000

### 4. `dvc.yaml`
- Defines data pipeline stages
- Tracks data and model versions

## 🔍 Understanding the Code

All Python files include **line-by-line comments** explaining:
- What each line does
- Why it's needed
- How it fits into the overall workflow

Key files to review:
- `src/train.py` - See how model training works
- `app/main.py` - See how API serving works

## 🐛 Troubleshooting

### Issue: Model file not found
**Solution:** Make sure you've run `python src/train.py` first to generate `models/model.pkl`

### Issue: Port already in use
**Solution:** Change the port:
```bash
uvicorn app.main:app --port 8001
```

### Issue: Dependencies not installing
**Solution:** Upgrade pip:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Issue: Docker build fails
**Solution:** Ensure `models/model.pkl` exists before building:
```bash
python src/train.py
docker build -t student-score-api .
```

### Issue: Import errors
**Solution:** Make sure virtual environment is activated and dependencies are installed

## 📚 Next Steps

1. **Experiment with different models** (Random Forest, XGBoost)
2. **Add more features** from your dataset
3. **Improve preprocessing** (handle missing values, feature engineering)
4. **Add unit tests** for your code
5. **Deploy to cloud** (AWS, Azure, GCP)
6. **Set up CI/CD** pipeline

## 📝 License

This project is for educational purposes.

## 🤝 Contributing

This is a workshop project. Feel free to experiment and modify!

---

**Happy Learning! 🎓**

For workshop instructions, see `GUIDE.md`


