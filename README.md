# 🎮 Steam Game Revenue Predictor Pro

![Data Science](https://img.shields.io/badge/Data_Science-AI-6366f1) ![FastAPI](https://img.shields.io/badge/FastAPI-Framework-10b981) ![Machine Learning](https://img.shields.io/badge/ML-XGBoost-blue)

A complete **End-to-End Machine Learning Pipeline** designed to predict Steam game revenue based on historical data. Featuring a premium Glassmorphism UI for real-time inference.

---

## 📽️ Support & Learn
Check out my YouTube channel for more Data Science and AI tutorials:
### 📺 [**CODE WITH BHUTTA G**](https://www.youtube.com/@codewithbhuttag)
> **Subscribe and learn about Data Science, Machine Learning, and Production-level AI!** 🚀

---

## 📁 Project Structure
- **`Data/`**: Contains the source dataset (`steam_games_2026.csv`).
- **`Models/`**: Stores trained models (`.pkl`), scalers, and encoders.
- **`src/train.py`**: The "Brain" of the project—handles data engineering, model comparison (XGBoost, Random Forest, Decision Tree), and evaluation.
- **`src/main.py`**: A high-performance FastAPI server serving the prediction model.
- **`template/index.html`**: A beautiful, modern Glassmorphism dashboard for users to interact with the model.

## 🛠️ Tech Stack
- **Python 3.10+**
- **Machine Learning**: Scikit-learn, XGBoost
- **API**: FastAPI, Uvicorn, Pydantic
- **Frontend**: HTML5, Vanilla CSS (Glassmorphism), JavaScript

## 🚀 Getting Started

### 1. Setup Environment
Run the included batch script to initialize the project, create a virtual environment, and install dependencies:
```powershell
./setup_env.bat
```

### 2. Train the Model
Ensure your dataset is in `Data/steam_games_2026.csv` and run:
```powershell
.venv\Scripts\activate
python src/train.py
```
This script will:
- Clean features (handle dates like `#######`).
- Engineer 'Revenue' based on price, discount, and reviews.
- Train multiple models and save the best one automatically.

### 3. Run the Dashboard
Start the production server:
```powershell
python src/main.py
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser to experience the **Steam Revenue Intel** dashboard.

## 📊 Dataset Features
The model trained on:
- **`AppID`, `Name`**: Identity features.
- **`Price_USD`, `Discount_Pct`**: Economic features.
- **`Review_Score_Pct`, `Total_Reviews`**: Popularity features.
- **`Estimated_Owners`, `24h_Peak_Players`**: Usage features.
- **`Primary_Genre`, `All_Tags`**: Categorical & Multi-label features.

---

## 🤝 Contributing
Feel free to fork this project and add more features! If you found this helpful, definitely check out **CODE WITH BHUTTA G** for deeper dives into AI development.

**Happy Coding!** 💻
