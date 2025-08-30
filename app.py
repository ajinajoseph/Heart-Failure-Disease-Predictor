from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import uvicorn
import os

app=FastAPI(title="Heart Failure Prediction API",version="1.0.0")
try:
    with open('model.pkl','rb') as file:
        model=pickle.load(file)
except:
    model= None
class PatientData(BaseModel):
    age: int
    anaemia: int 
    creatinine_phosphokinase: float
    diabetes: int  # 0 or 1
    ejection_fraction: float
    high_blood_pressure: int  # 0 or 1
    platelets: float
    serum_creatinine: float
    serum_sodium: float
    sex: int  
    smoking: int  
    time: int
@app.post("/predict")
def predict(data:PatientData):
    if model is None:
        raise HTTPException(status_code=500,detail="Model not loaded")
    # Convert to array
    features = [
        data.age, data.anaemia, data.creatinine_phosphokinase, 
        data.diabetes, data.ejection_fraction, data.high_blood_pressure,
        data.platelets, data.serum_creatinine, data.serum_sodium,
        data.sex, data.smoking, data.time
    ]
    features_array=np.array(features).reshape(1,-1)
    prediction=model.predict(features_array)[0]
    probability=model.predict_proba(features_array)[0][1]

    return{
        "prediction":int(prediction),
        "probability":float(probability),
        "risk":"High Risk" if prediction ==1 else "low Risk"
    }
@app.get("/")
def root():
    return{"message":"Heart Failure Prediction API","docs":"/docs"}
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)