import streamlit as st
import pandas as pd
import joblib

artifact = joblib.load("house_price_model.joblib")

model = artifact["model"]
scaler = artifact["scaler"]
features = artifact["features"]

st.title("House Price Prediction System")

sqft = st.number_input("Square Footage", value=2500)

bedrooms = st.number_input("Bedrooms", value=3)

bathrooms = st.number_input("Bathrooms", value=2)

lot_size = st.number_input("Lot Size", value=2.5)

garage = st.number_input("Garage Size", value=1)

quality = st.slider(
    "Neighborhood Quality",
    1,
    10,
    7
)

age = st.number_input("House Age", value=20)

if st.button("Predict Price"):

    new_house = pd.DataFrame([{
        "Square_Footage": sqft,
        "Num_Bedrooms": bedrooms,
        "Num_Bathrooms": bathrooms,
        "Lot_Size": lot_size,
        "Garage_Size": garage,
        "Neighborhood_Quality": quality,
        "House_Age": age
    }])

    X = scaler.transform(
        new_house[features]
    )

    prediction = model.predict(X)[0]

    st.success(
        f"Predicted Price: ${prediction:,.2f}"
    )