# from fastapi import FASTAPI 
# from pydantic import BaseModel, Field
# import joblib 
# import numpy as np

# model =joblib.load("student_dropout_model.pkl")
# features =joblib.load("model_features.pkl")

# app =FASTAPI(
#     title ="Student Dropout Prediction API",
#     description = "Predict What kind of student will drop out in the course",
#     version ="1.0"
# )

# class StudentData(BaseModel):
#     completion_rate: float = Field(...,example =0.45)
#     login_frequency: float = Field(...,example =3.2)
#     last_activity_days_ago:int = Field(..., example =12)
#     courses_enrolled: int= Field(..., example =4)
#     forum_posts_count:int= Field(..., example =2)
#     engagement_score: float= Field(..., example =4)
    
    
# @app.get("/")
# def home():
#     return {"message": "Student Dropout Prediction API is ready."}


# @app.post("/predict")
# def predict(data: StudentData):
    
#     input_data = np.array([[
#         data.completion_rate,
#         data.login_frequency,
#         data.last_activity_days_ago,
#         data.courses_enrolled,
#         data.forum_posts_count,
#         data.forum_posts_count
        
#     ]])
    
    
#     prediction =model.predict(input_data)[0]
    
#     return {"prediction": int(prediction)}
    
    
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Load model and feature order
model = joblib.load("student_dropout_model.pkl")
features = joblib.load("model_features.pkl")

app = FastAPI(
    title="Student Dropout Prediction API",
    description="Predict which students are most likely to drop out of a course",
    version="1.0"
)

class StudentData(BaseModel):
    completion_rate: float = Field(..., example=0.45)
    login_frequency: float = Field(..., example=3.2)
    last_activity_days_ago: int = Field(..., example=12)
    courses_enrolled: int = Field(..., example=4)
    forum_posts_count: int = Field(..., example=2)
    engagement_score: float = Field(..., example=4.0)

@app.get("/")
def home():
    return {
        "message": "Student Dropout Prediction API is ready."
    }

@app.post("/predict")
def predict(data: StudentData):

    input_dict = {
        "completion_rate": data.completion_rate,
        "login_frequency": data.login_frequency,
        "last_activity_days_ago": data.last_activity_days_ago,
        "courses_enrolled": data.courses_enrolled,
        "forum_posts_count": data.forum_posts_count,
        "engagement_score": data.engagement_score
    }

    input_df = pd.DataFrame([input_dict])

    # Arrange columns exactly the way the model was trained
    input_df = input_df[features]

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        result = "Likely to Drop Out"
    else:
        result = "Not Likely to Drop Out"

    return {
        "prediction": int(prediction),
        "result": result
    }