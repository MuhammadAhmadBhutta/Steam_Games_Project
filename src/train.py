import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Config & Folders
DATA_PATH = 'Data/steam_games_2026.csv'
MODELS_DIR = 'Models'

if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df):
    print("Starting data engineering & preprocessing...")
    
    # --- Feature Engineering: Revenue ---
    # Revenue = (Price_USD * (1 - Discount_Pct/100)) * Total_Reviews
    df['Revenue'] = (df['Price_USD'] * (1 - df['Discount_Pct'] / 100)) * df['Total_Reviews']
    
    # --- Handling '#######' Dates ---
    # We'll replace them with NaN and then fill or drop. 
    # Or simply drop them if they are too many, or replace with common date.
    df['Release_Date'] = df['Release_Date'].replace('#######', np.nan)
    df['Release_Date'] = pd.to_datetime(df['Release_Date'], errors='coerce')
    
    # Feature for date: year, month
    df['Release_Year'] = df['Release_Date'].dt.year.fillna(df['Release_Date'].dt.year.median() if not df['Release_Date'].isna().all() else 2024)
    df['Release_Month'] = df['Release_Date'].dt.month.fillna(6) # midpoint
    
    # Drop columns we don't need for direct training
    df = df.drop(columns=['AppID', 'Name', 'Release_Date', 'Steam_Deck_Status'])

    # --- Encoding: Primary_Genre (One-Hot) ---
    print("Encoding Primary_Genre...")
    one_hot = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    genre_encoded = one_hot.fit_transform(df[['Primary_Genre']])
    genre_cols = one_hot.get_feature_names_out(['Primary_Genre'])
    df_genre = pd.DataFrame(genre_encoded, columns=genre_cols, index=df.index)
    
    # --- Encoding: All_Tags (Multi-Label Binarizer) ---
    print("Encoding All_Tags...")
    # Assuming Tags are separated by comma. Clean tags too.
    df['Tag_List'] = df['All_Tags'].apply(lambda x: [t.strip() for t in str(x).split(',')] if pd.notnull(x) else [])
    mlb = MultiLabelBinarizer()
    tags_encoded = mlb.fit_transform(df['Tag_List'])
    tag_cols = [f"Tag_{c}" for c in mlb.classes_]
    df_tags = pd.DataFrame(tags_encoded, columns=tag_cols, index=df.index)
    
    # --- Final Dataframe ---
    # Dropping original columns
    df = df.drop(columns=['Primary_Genre', 'All_Tags', 'Tag_List'])
    
    # Combine everything
    processed_df = pd.concat([df, df_genre, df_tags], axis=1)
    
    # Handle any remaining NaNs
    processed_df = processed_df.fillna(0)
    
    return processed_df, one_hot, mlb

def train_models(df):
    X = df.drop('Revenue', axis=1)
    y = df['Revenue']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
        'DecisionTree': DecisionTreeRegressor(random_state=42),
        'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    }
    
    best_model = None
    best_score = -np.inf
    results = {}

    print("\nEvaluating Models:")
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        
        results[name] = {'R2': r2, 'MAE': mae, 'RMSE': rmse}
        print(f"Model: {name} | R2 Score: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")
        
        if r2 > best_score:
            best_score = r2
            best_model = model
            best_model_name = name

    print(f"\nBest Model: {best_model_name} with R2: {best_score:.4f}")
    return best_model, scaler, results

def save_artifacts(model, scaler, one_hot, mlb):
    print("Saving model and encoders to 'Models/' folder...")
    joblib.dump(model, os.path.join(MODELS_DIR, 'best_model.pkl'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
    joblib.dump(one_hot, os.path.join(MODELS_DIR, 'genre_encoder.pkl'))
    joblib.dump(mlb, os.path.join(MODELS_DIR, 'tags_encoder.pkl'))
    print("All artifacts saved successfully!")

if __name__ == "__main__":
    try:
        df = load_data(DATA_PATH)
        processed_df, one_hot, mlb = preprocess_data(df)
        best_model, scaler, results = train_models(processed_df)
        save_artifacts(best_model, scaler, one_hot, mlb)
    except Exception as e:
        print(f"Error occurred: {str(e)}")
