from fastapi import FastAPI
import numpy as np

from app.model import load_model
from app.schemas import DiabetesInput, PredictionResponse

app = FastAPI(title="Diabetes Prediction API")

model = load_model()

@app.get("/")
def home():
    return {"message": "API is running"}

@app.post("/predict", response_model=PredictionResponse)
def predict(data: DiabetesInput):

    # Convert sex into the dataset's numeric encoding.
    sex_mapping = {
        "male": 1,
        "female": 2
    }

    features = [[
        data.age,
        sex_mapping[data.sex],
        data.bmi,
        data.bp,
        data.s1,
        data.s2,
        data.s3,
        data.s4,
        data.s5,
        data.s6
    ]]

    prediction = model.predict(np.array(features))

    return {
        "prediction": float(prediction[0])
    }