from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os
import numpy as np

app = FastAPI(title="Steam Game Revenue Predictor API")

MODELS_DIR = 'Models'

try:
    model = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
    genre_encoder = joblib.load(os.path.join(MODELS_DIR, 'genre_encoder.pkl'))
    tags_encoder = joblib.load(os.path.join(MODELS_DIR, 'tags_encoder.pkl'))
    print("Models and Encoders loaded successfully!")
except Exception as e:
    print(f"Warning: Models or Encoders not found. Run train.py first. Error: {e}")

class GameInput(BaseModel):
    AppID: int
    Name: str
    Release_Date: str
    Primary_Genre: str
    All_Tags: str
    Price_USD: float
    Discount_Pct: float = Field(alias="Discount_Pct")
    Review_Score_Pct: float = Field(alias="Review_Score_Pct")
    Total_Reviews: int
    Estimated_Owners: int
    Peak_Players_24h: int = Field(alias="24h_Peak_Players")

@app.post("/predict")
async def predict_revenue(game: GameInput):
    try:
        # Preprocessing input
        input_dict = game.dict()
        
        # Handle '#######' dates or any other formats
        release_date_str = input_dict['Release_Date'].replace('#######', '2024-01-01')
        release_date = pd.to_datetime(release_date_str, errors='coerce')
        
        release_year = release_date.year if pd.notnull(release_date) else 2024
        release_month = release_date.month if pd.notnull(release_date) else 6
        
        # Numeric features (must match training feature order!)
        numeric_features = {
            'Price_USD': game.Price_USD,
            'Discount_Pct': game.Discount_Pct,
            'Review_Score_Pct': game.Review_Score_Pct,
            'Total_Reviews': game.Total_Reviews,
            'Estimated_Owners': game.Estimated_Owners,
            '24h_Peak_Players': game.Peak_Players_24h,
            'Release_Year': release_year,
            'Release_Month': release_month
        }
        df_numeric = pd.DataFrame([numeric_features])
        
        # Genre Encoding (One-Hot)
        genre_encoded = genre_encoder.transform(pd.DataFrame([[game.Primary_Genre]], columns=['Primary_Genre']))
        genre_cols = genre_encoder.get_feature_names_out(['Primary_Genre'])
        df_genre = pd.DataFrame(genre_encoded, columns=genre_cols)
        
        # Tags Encoding (Multi-Label Binarizer)
        tag_list = [t.strip() for t in str(game.All_Tags).split(',')]
        tags_binarized = tags_encoder.transform([tag_list])
        tag_cols = [f"Tag_{c}" for c in tags_encoder.classes_]
        df_tags = pd.DataFrame(tags_binarized, columns=tag_cols)
        
        # Combine everything (order must match training!)
        final_input_df = pd.concat([df_numeric, df_genre, df_tags], axis=1)
        
        # Scaling
        input_scaled = scaler.transform(final_input_df)
        
        # Prediction
        prediction = model.predict(input_scaled)
        
        return {
            "game_name": game.Name,
            "predicted_revenue": round(float(prediction[0]), 2)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/", response_class=HTMLResponse)
def home():
    try:
        with open("template/index.html", "r") as f:
            content = f.read()
        return HTMLResponse(content=content)
    except Exception:
        return HTMLResponse("<h1>Prediction Dashboard</h1><p>Template not found. Check 'template/index.html'</p>")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
