import streamlit as st
import joblib
import pandas as pd
from haversine import haversine, Unit
from sklearn.base import BaseEstimator, TransformerMixin

# --- Recreate DistanceAdder class (must match what you used during training) ---
class DistanceAdder(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["Distance"] = X.apply(
            lambda row: haversine(
                (row["Store_Latitude"], row["Store_Longitude"]),
                (row["Drop_Latitude"], row["Drop_Longitude"]),
                unit=Unit.KILOMETERS,
            ),
            axis=1,
        )
        return X
# ------------------------------------------------------------------------------

# Load the trained pipeline(includes preprocessing + model)
pipeline = joblib.load("amazon_delivery_pipeline.pkl")

st.title('Amazon Delivery Time Prediction App')

st.write('Fill in the details below and get an estimated *Delivery Time* in minutes')


# User inputs 
age = st.number_input("Agent Age", min_value=18, max_value=70, step=1)
rating = st.number_input("Agent Rating", min_value=1.0, max_value=5.0, step=0.1)

weather = st.selectbox("Weather", ["Sunny", "Stormy", "Cloudy", "Sandstorms"])
traffic = st.selectbox("Traffic", ["Low", "Medium", "High", "Jam"])
vehicle = st.selectbox("Vehicle", ["motorcycle", "scooter"])
area = st.selectbox("Area", ["Urban", "Metropolitan", "Semi-Urban"])
category = st.selectbox("Category", ["Grocery", "Clothes", "Food", "Electronics"])

store_lat = st.number_input("Store Latitude", step=0.0001, format="%.4f")
store_long = st.number_input("Store Longitude", step=0.0001, format="%.4f")
drop_lat = st.number_input("Drop Latitude", step=0.0001, format="%.4f")
drop_long = st.number_input("Drop Longitude", step=0.0001, format="%.4f")

order_date = st.date_input("Order Date")
order_time = st.time_input("Order Time")
pickup_time = st.time_input("Pickup Time")


# Prepare input for prediction
input_data = pd.DataFrame([{
             "Agent_Age": age,
             "Agent_Rating": rating,
             "Weather": weather,
             "Traffic": traffic,
             "Vehicle": vehicle,
             "Area": area,
             "Category": category,
             "Store_Latitude": store_lat,
             "Store_Longitude": store_long,
             "Drop_Latitude": drop_lat,
             "Drop_Longitude": drop_long,
             "Order_Date": str(order_date),   # convert to string if pipeline used string dates
             "Order_Time": str(order_time),
             "Pickup_Time": str(pickup_time)
}])

# Predictions
if st.button("Predict"):
    prediction = pipeline.predict(input_data)[0]
    st.success(f"Estimated Delivery Time: {prediction:.2f} minutes")
