from pydantic import BaseModel
from typing import Literal

class DiabetesInput(BaseModel):
    age: float
    sex: Literal["male", "female"]
    bmi: float
    bp: float
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float
    s6: float

class PredictionResponse(BaseModel):
    prediction: float