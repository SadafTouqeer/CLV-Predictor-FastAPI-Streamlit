from fastapi import FastAPI # type: ignore
from pydantic import BaseModel # type: ignore
import pickle
import pandas as pd # type: ignore
import numpy as np

# 1. Initialize the FastAPI app
app = FastAPI()

# 2. Load the trained components
try:
    # Using 'with' is safer for opening files
    with open("rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("feature_cols.pkl", "rb") as f:
        features = pickle.load(f)
    print("✅ All model files loaded successfully!")
    print(f"📦 Expected Features: {features}")
except Exception as e:
    print(f"❌ Error loading files: {e}")

# 3. Define the structure (Modern Pydantic V2)
class CustomerData(BaseModel):
    MonthlyFrequency: float
    Recency_days: float
    Tenure_days: float
    DailyValue: float
    Frequency: float
    AvgOrderValue: float

# 4. Home route
@app.get("/")
def home():
    return {"message": "CLV Prediction API is Online!"}

# 5. The Prediction Route
@app.post("/predict")
def predict_clv(data: CustomerData):
    try:
        # Step A: Convert using modern dump
        input_dict = data.model_dump()
        
        # Step B: Create DataFrame and FORCE column order
        # This is critical for the scaler to work
        input_df = pd.DataFrame([input_dict])
        input_df = input_df[features] 
        
        # Step C: Scale the data
        scaled_array = scaler.transform(input_df)
        
        # Step D: Convert back to DataFrame to keep feature names
        # This stops the "UserWarning" and helps the Random Forest
        scaled_df = pd.DataFrame(scaled_array, columns=features)
        
        # Step E: Make the prediction
        prediction = model.predict(scaled_df)
        
        # --- LOGGING FOR DEBUGGING ---
        print("\n" + "="*40)
        print(f"📥 RAW INPUT: {input_dict}")
        print(f"📏 SCALED (First 2): {scaled_array[0][:2]}")
        print(f"💰 RESULT: {prediction[0]}")
        print("="*40)
        
        return {
            "status": "success",
            "Predicted_CLV": round(float(prediction[0]), 2)
        }
        
    except Exception as e:
        print(f"❌ ERROR DURING PREDICTION: {str(e)}")
        return {
            "status": "error",
            "message": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    # Make sure port 8000 is free! 
    # Use: Stop-Process -Id (Get-NetTCPConnection -LocalPort 8000).OwningProcess -Force
    uvicorn.run(app, host="127.0.0.1", port=8000)