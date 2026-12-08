# House Price Prediction (Linear Regression)

A machine learning project that predicts house prices from square footage, bedrooms,
bathrooms, lot size, garage size, neighborhood quality and house age. It includes a
Streamlit web app for making predictions.

## Project structure
```
House_Price_Prediction/
├── house_price_model.joblib   # trained model + scaler + feature list
├── streamlit_app.py           # web app
├── requirements.txt           # dependencies
└── README.md
```

## How the model was built
1. **Data cleaning**: checked missing values, duplicates and invalid values (none found in 1000 rows)
2. **Feature engineering**: `Year_Built` converted to `House_Age`
3. **Outliers**: IQR method (1.5 x IQR); no outliers found
4. **Split**: 80% train / 20% test
5. **Scaling**: `StandardScaler`, fitted on the training set only to avoid data leakage
6. **Model**: `LinearRegression`

## Results
| Metric | Test set |
|---|---|
| R² | 0.998 |
| MAE | about 8,175 |
| RMSE | about 10,071 |
| 5-fold CV R² | 0.9985 |

Square footage is by far the strongest predictor (correlation 0.99 with price).
The dataset looks synthetic, so real-world data would give lower scores.

## Run the app
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Then open http://localhost:8501 in your browser.

## Use the model in Python
```python
import joblib, pandas as pd

b = joblib.load("house_price_model.joblib")
house = pd.DataFrame([{
    "Square_Footage": 2500, "Num_Bedrooms": 3, "Num_Bathrooms": 2,
    "Lot_Size": 2.5, "Garage_Size": 1, "Neighborhood_Quality": 7, "House_Age": 20,
}])[b["features"]]
print(b["model"].predict(b["scaler"].transform(house))[0])
```

## Notes
- The model was saved with scikit-learn 1.9.1. If you see a version warning, retrain by
  running the training script/notebook and re-save the model.
- Inputs outside the training range (500-5000 sqft, 1-5 bedrooms, etc.) are extrapolations
  and less reliable.
